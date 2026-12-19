"""Controlled LangGraph workflow for medical and hospital action requests."""

import logging
from collections.abc import Sequence
from typing import Literal, cast

from langgraph.graph import END, START, StateGraph

from medical_chatbot.chat import (
    ActionName,
    ActionResponse,
    ActionStatus,
    BookingData,
    BookingDraft,
    BranchesData,
    ChatRequest,
    ChatResponse,
    ChatRole,
    ClarificationOption,
    ConversationState,
    DoctorsData,
    InMemorySessionStore,
    Intent,
    IntentResult,
    Language,
    MedicalResponse,
    MessageResponse,
    SessionStore,
    SpecialtiesData,
    Urgency,
)
from medical_chatbot.domain import Branch, Doctor, Specialty
from medical_chatbot.knowledge import MedicalRetriever, RetrievedPassage
from medical_chatbot.llm import (
    NoMatchingGuidance,
    IntentClassifier,
    MedicalResponder,
    QueryRewriter,
    RecentTurnsQueryRewriter,
)
from medical_chatbot.safety import SafetyTriageResult, SafetyTriageService, TriageLevel
from medical_chatbot.safety.text import detect_language, tokenize
from medical_chatbot.services import (
    EntityNotFoundError,
    HospitalDirectory,
    HospitalEntityResolver,
    ResolutionStatus,
)
from medical_chatbot.services.entity_resolver import EntityResolution
from medical_chatbot.workflow.state import ChatState


logger = logging.getLogger(__name__)

AFFIRMATIVE_REPLIES = frozenset(
    token
    for word in (
        "yes", "yeah", "yep", "sure", "ok", "okay",
        "نعم", "أيوه", "أيوة", "اه", "آه", "أكيد", "تمام", "طيب", "ماشي", "يلا", "اوكي",
    )
    for token in tokenize(word)
)

NEGATIVE_REPLIES = frozenset(
    token
    for word in ("no", "nope", "nah", "cancel", "لا", "لاء", "بلاش", "الغي")
    for token in tokenize(word)
)
# "مش" alone is too common ("مش فاهم"), so only "مش عايز" and its forms count.
NOT_WANTING = frozenset(
    token for word in ("عايز", "عايزة", "عاوز", "عاوزة") for token in tokenize(word)
)


def is_declining(message: str) -> bool:
    """A short reply that says no, such as "no", "I told you no" or "لا شكرا"."""
    tokens = tokenize(message)
    if not tokens or len(tokens) > 5:
        return False
    if any(token in NEGATIVE_REPLIES for token in tokens):
        return True
    return any(
        first == "مش" and second in NOT_WANTING
        for first, second in zip(tokens, tokens[1:])
    )


class ChatWorkflow:
    """Orchestrate one conversational turn through explicit graph branches."""

    def __init__(
        self,
        *,
        classifier: IntentClassifier,
        medical_retriever: MedicalRetriever,
        medical_responder: MedicalResponder,
        directory: HospitalDirectory,
        safety_triage: SafetyTriageService,
        query_rewriter: QueryRewriter | None = None,
        resolver: HospitalEntityResolver | None = None,
        session_store: SessionStore | None = None,
    ) -> None:
        self._classifier = classifier
        self._medical_retriever = medical_retriever
        self._medical_responder = medical_responder
        self._directory = directory
        self._safety_triage = safety_triage
        self._query_rewriter = query_rewriter or RecentTurnsQueryRewriter()
        self._resolver = resolver or HospitalEntityResolver(directory)
        self._session_store = session_store or InMemorySessionStore()
        self._graph = self._build_graph()

    def invoke(self, request: ChatRequest) -> ChatResponse:
        """Run one validated user request and return its final response."""
        result = self._graph.invoke({"request": request})
        return cast(ChatResponse, result["response"])

    def _build_graph(self):
        builder = StateGraph(ChatState)
        builder.add_node("load_history", self._load_history)
        builder.add_node("safety_triage", self._run_safety_triage)
        builder.add_node("emergency_response", self._emergency_response)
        builder.add_node("classify_intent", self._classify_intent)
        builder.add_node("retrieve_medical_context", self._retrieve_medical_context)
        builder.add_node("generate_medical_response", self._generate_medical_response)
        builder.add_node("handle_action", self._handle_action)
        builder.add_node("small_talk_response", self._small_talk_response)
        builder.add_node("save_history", self._save_history)

        builder.add_edge(START, "load_history")
        builder.add_edge("load_history", "safety_triage")
        builder.add_conditional_edges(
            "safety_triage",
            self._route_triage,
            {
                "emergency": "emergency_response",
                "continue": "classify_intent",
            },
        )
        builder.add_edge("emergency_response", "save_history")
        builder.add_conditional_edges(
            "classify_intent",
            self._route_intent,
            {
                "medical": "retrieve_medical_context",
                "action": "handle_action",
                "small_talk": "small_talk_response",
                "answered": "save_history",
            },
        )
        builder.add_edge("small_talk_response", "save_history")
        builder.add_edge("retrieve_medical_context", "generate_medical_response")
        builder.add_edge("generate_medical_response", "save_history")
        builder.add_edge("handle_action", "save_history")
        builder.add_edge("save_history", END)
        return builder.compile(name="medical-chatbot")

    def _load_history(self, state: ChatState) -> dict:
        request = state["request"]
        return {
            "history": self._session_store.get_history(request.session_id),
            "conversation": self._session_store.get_state(request.session_id),
        }

    def _run_safety_triage(self, state: ChatState) -> dict:
        request = state["request"]
        triage = self._safety_triage.evaluate(request.message, state["history"])
        return {"triage": triage}

    @staticmethod
    def _route_triage(state: ChatState) -> Literal["emergency", "continue"]:
        if state["triage"].level is TriageLevel.EMERGENCY:
            return "emergency"
        return "continue"

    def _emergency_response(self, state: ChatState) -> dict:
        triage = state["triage"]
        answer = self._text(
            triage.language,
            en=(
                "These symptoms may need immediate medical attention. Call your "
                "local emergency number now (123 in Egypt, 997 in Saudi Arabia) "
                "or go to the nearest emergency department. Do not wait for a "
                "regular appointment."
            ),
            ar=(
                "قد تتطلب هذه الأعراض عناية طبية فورية. اتصل برقم الطوارئ المحلي "
                "الآن (123 في مصر، 997 في السعودية) أو توجّه إلى أقرب قسم طوارئ. "
                "لا تنتظر موعدًا عاديًا."
            ),
        )
        response = MedicalResponse(
            language=triage.language,
            answer=answer,
            urgency=Urgency.EMERGENCY,
            suggested_specialty_id=None,
            sources=triage.matched_rule_ids,
        )
        return {"response": response}

    def _classify_intent(self, state: ChatState) -> dict:
        request = state["request"]
        try:
            result = self._classifier.classify(request.message, state["history"])
        except Exception:
            # Safety rules have already run, so an emergency is still caught.
            logger.warning("intent classifier failed", exc_info=True)
            language = detect_language(request.message)
            return {
                "intent_result": IntentResult(intent=Intent.UNKNOWN, language=language),
                "response": self._unavailable_response(language),
            }
        conversation = state["conversation"]
        mentions_entity = any(
            (result.branch_name, result.specialty_name, result.doctor_name)
        )
        booking_in_play = (
            conversation.pending_action is ActionName.BOOK_APPOINTMENT
            or conversation.booking_offered
        )
        # "no" to a booking question or offer ends it, whatever the model
        # called it. "No, Alexandria" names something, so it continues instead.
        if booking_in_play and not mentions_entity and is_declining(request.message):
            return {
                "intent_result": result.model_copy(update={"intent": Intent.SMALL_TALK}),
                "response": self._declined_booking_response(
                    detect_language(request.message), conversation.booking
                ),
                "declined_booking": True,
            }
        result = self._continue_conversation(result, request.message, conversation)
        return {"intent_result": result}

    def _declined_booking_response(
        self, language: Language, draft: BookingDraft
    ) -> MessageResponse:
        """Confirm nothing was booked, and say where else the specialty is."""
        answer = self._text(
            language,
            en="No problem, I haven't booked anything.",
            ar="لا مشكلة، لم أحجز أي موعد.",
        )
        if draft.specialty_id and draft.branch_id:
            specialty = self._known(self._directory.get_specialty, draft.specialty_id).value
            others = [
                branch
                for branch in self._directory.list_branches()
                if draft.specialty_id in branch.specialty_ids
                and branch.id != draft.branch_id
            ]
            if specialty and others:
                separator = "، " if language is Language.ARABIC else ", "
                names = separator.join(
                    b.name.ar if language is Language.ARABIC else b.name.en
                    for b in others
                )
                answer += " " + self._text(
                    language,
                    en=f"{specialty.name.en} is also available at: {names}. Tell me "
                    "if you'd like one of those, or another doctor.",
                    ar=f"يتوفر تخصص {specialty.name.ar} أيضًا في: {names}. أخبرني إذا "
                    "كنت تفضل أحدها، أو طبيبًا آخر.",
                )
        answer += " " + self._text(
            language,
            en="How else can I help?",
            ar="كيف يمكنني مساعدتك أيضًا؟",
        )
        return MessageResponse(language=language, answer=answer)

    @staticmethod
    def _continue_conversation(
        result: IntentResult,
        message: str,
        conversation: ConversationState,
    ) -> IntentResult:
        """Read short replies as answers to the bot's previous turn.

        "Cairo" after "Which branch?" continues the pending action, and "yes"
        after a booking offer starts a booking.
        """
        tokens = tokenize(message)
        is_affirmative = (
            bool(tokens) and tokens[0] in AFFIRMATIVE_REPLIES and len(tokens) <= 4
        )
        # A short "yes" right after a booking offer accepts it, whatever the
        # model called it (it labelled the Egyptian "أيوه" as small talk).
        booking_pending = conversation.pending_action is ActionName.BOOK_APPOINTMENT
        if (conversation.booking_offered or booking_pending) and is_affirmative:
            return result.model_copy(update={"intent": Intent.BOOK_APPOINTMENT})

        pending = conversation.pending_action
        mentions_entity = any(
            (result.branch_name, result.specialty_name, result.doctor_name)
        )
        # A bare name answering "Which doctor?" continues the booking, even if
        # the model read it as a request for that doctor's profile.
        answers_booking_question = (
            pending is ActionName.BOOK_APPOINTMENT
            and result.intent in {Intent.FIND_DOCTOR, Intent.SMALL_TALK}
            and len(tokens) <= 4
        )
        if result.intent not in {Intent.MEDICAL_QUESTION, Intent.UNKNOWN} and not (
            answers_booking_question
        ):
            return result

        if pending not in {None, ActionName.UNKNOWN} and mentions_entity:
            return result.model_copy(update={"intent": Intent(pending.value)})
        return result

    @staticmethod
    def _route_intent(
        state: ChatState,
    ) -> Literal["medical", "action", "small_talk", "answered"]:
        if state.get("response") is not None:  # answered while classifying
            return "answered"
        intent = state["intent_result"].intent
        if intent is Intent.MEDICAL_QUESTION:
            return "medical"
        if intent is Intent.SMALL_TALK:
            return "small_talk"
        return "action"

    def _small_talk_response(self, state: ChatState) -> dict:
        """Answer greetings and thanks with the assistant's identity."""
        language = state["intent_result"].language
        hospitals = self._directory.list_hospitals()
        name = hospitals[0].name if hospitals else None
        hospital_en = name.en if name else "our hospital group"
        hospital_ar = name.ar if name else "مجموعتنا الطبية"
        answer = self._text(
            language,
            en=(
                f"Hello! I'm the {hospital_en} assistant. Tell me about your "
                "symptoms, or ask me about our branches, specialties, and "
                "doctors, and I can help you book an appointment."
            ),
            ar=(
                f"أهلًا بك! أنا مساعد {hospital_ar}. أخبرني بالأعراض التي تشعر "
                "بها، أو اسألني عن فروعنا وتخصصاتنا وأطبائنا، ويمكنني مساعدتك "
                "في حجز موعد."
            ),
        )
        return {"response": MessageResponse(language=language, answer=answer)}

    def _retrieve_medical_context(self, state: ChatState) -> dict:
        request = state["request"]
        intent_result = state["intent_result"]
        query = self._query_rewriter.rewrite(request.message, state["history"])
        passages = self._medical_retriever.retrieve(query, intent_result.language)
        return {"retrieval_query": query, "passages": passages}

    def _generate_medical_response(self, state: ChatState) -> dict:
        request = state["request"]
        passages = state["passages"]
        if passages:
            try:
                response = self._medical_responder.generate(
                    request.message,
                    state["history"],
                    passages,
                )
            except NoMatchingGuidance:
                response = self._no_context_response(state["intent_result"].language)
            except Exception:
                logger.warning("medical responder failed", exc_info=True)
                response = self._passage_fallback_response(
                    state["intent_result"].language, passages[0]
                )
        else:
            response = self._no_context_response(state["intent_result"].language)
        response = self._with_booking_suggestion(response)
        return {"response": self._apply_urgent_triage(response, state["triage"])}

    def _with_booking_suggestion(self, response: MedicalResponse) -> MedicalResponse:
        """End every non-emergency medical answer with a booking offer."""
        specialty = None
        if response.suggested_specialty_id is not None:
            try:
                specialty = self._directory.get_specialty(
                    response.suggested_specialty_id
                )
            except EntityNotFoundError:
                specialty = None

        if specialty is None:
            suggestion = self._text(
                response.language,
                en="Would you like me to book an appointment with one of our doctors?",
                ar="هل تودّ أن أحجز لك موعدًا مع أحد أطبائنا؟",
            )
        else:
            suggestion = self._text(
                response.language,
                en=(
                    "Would you like me to book an appointment with one of our "
                    f"{specialty.name.en} doctors?"
                ),
                ar=f"هل تودّ أن أحجز لك موعدًا مع أحد أطباء {specialty.name.ar} لدينا؟",
            )

        return response.model_copy(
            update={
                "answer": f"{response.answer} {suggestion}",
                # Drop an id the model invented so clients never receive it.
                "suggested_specialty_id": specialty.id if specialty else None,
            }
        )

    def _apply_urgent_triage(
        self,
        response: MedicalResponse,
        triage: SafetyTriageResult,
    ) -> MedicalResponse:
        """Raise a routine answer when triage found urgent warning signs."""
        if triage.level is not TriageLevel.URGENT:
            return response
        if response.urgency in {Urgency.URGENT, Urgency.EMERGENCY}:
            return response

        notice = self._text(
            response.language,
            en=(
                "Some of the symptoms you describe should be checked by a doctor "
                "soon, ideally today."
            ),
            ar="بعض الأعراض التي تصفها تستدعي فحصًا من طبيب قريبًا، ويُفضّل اليوم.",
        )
        new_rule_ids = [
            rule_id
            for rule_id in triage.matched_rule_ids
            if rule_id not in response.sources
        ]
        sources = [*response.sources, *new_rule_ids]
        return response.model_copy(
            update={
                "answer": f"{notice} {response.answer}",
                "urgency": Urgency.URGENT,
                "sources": sources,
            }
        )

    def _handle_action(self, state: ChatState) -> dict:
        intent = state["intent_result"].intent
        handlers = {
            Intent.LIST_BRANCHES: self._list_branches,
            Intent.LIST_SPECIALTIES: self._list_specialties,
            Intent.LIST_DOCTORS: self._list_doctors,
            Intent.FIND_DOCTOR: self._find_doctor,
            Intent.UNKNOWN: self._unknown_action,
        }
        if intent is Intent.BOOK_APPOINTMENT:
            response, draft = self._book_appointment(state)
            return {"response": response, "booking_draft": draft}
        handler = handlers.get(intent, self._unknown_action)
        return {"response": handler(state)}

    def _list_branches(self, state: ChatState) -> ActionResponse:
        del state
        return ActionResponse(
            action=ActionName.LIST_BRANCHES,
            status=ActionStatus.READY,
            data=BranchesData(branches=self._directory.list_branches()),
        )

    def _list_specialties(self, state: ChatState) -> ActionResponse:
        intent_result = state["intent_result"]
        branch = self._resolver.resolve_branch(intent_result.branch_name)
        if branch.status is not ResolutionStatus.RESOLVED:
            return self._resolution_clarification(
                action=ActionName.LIST_SPECIALTIES,
                field="branch",
                status=branch.status,
                language=intent_result.language,
                candidates=list(branch.matches) or self._directory.list_branches(),
            )

        resolved_branch = branch.value
        assert resolved_branch is not None
        return ActionResponse(
            action=ActionName.LIST_SPECIALTIES,
            status=ActionStatus.READY,
            data=SpecialtiesData(
                branch=resolved_branch,
                specialties=self._directory.list_specialties(resolved_branch.id),
            ),
        )

    def _list_doctors(self, state: ChatState) -> ActionResponse:
        intent_result = state["intent_result"]
        branch = self._resolver.resolve_branch(intent_result.branch_name)
        specialty = self._resolver.resolve_specialty(intent_result.specialty_name)

        for field, resolution in (("branch", branch), ("specialty", specialty)):
            if resolution.status in {
                ResolutionStatus.NOT_FOUND,
                ResolutionStatus.AMBIGUOUS,
            }:
                return self._resolution_clarification(
                    action=ActionName.LIST_DOCTORS,
                    field=field,
                    status=resolution.status,
                    language=intent_result.language,
                    candidates=list(resolution.matches),
                )

        resolved_branch = branch.value
        resolved_specialty = specialty.value
        doctors = self._directory.list_doctors(
            branch_id=resolved_branch.id if resolved_branch else None,
            specialty_id=resolved_specialty.id if resolved_specialty else None,
        )
        return ActionResponse(
            action=ActionName.LIST_DOCTORS,
            status=ActionStatus.READY,
            data=DoctorsData(
                branch=resolved_branch,
                specialty=resolved_specialty,
                doctors=doctors,
            ),
        )

    def _find_doctor(self, state: ChatState) -> ActionResponse:
        intent_result = state["intent_result"]
        resolution = self._resolver.resolve_doctor(intent_result.doctor_name)
        if resolution.status is not ResolutionStatus.RESOLVED:
            return self._resolution_clarification(
                action=ActionName.FIND_DOCTOR,
                field="doctor",
                status=resolution.status,
                language=intent_result.language,
                candidates=list(resolution.matches),
            )

        doctor = resolution.value
        assert doctor is not None
        return ActionResponse(
            action=ActionName.FIND_DOCTOR,
            status=ActionStatus.READY,
            data=DoctorsData(doctors=[doctor]),
        )

    def _book_appointment(
        self,
        state: ChatState,
    ) -> tuple[ActionResponse, BookingDraft]:
        """Merge this turn's names with the session draft, then verify them."""
        intent_result = state["intent_result"]
        draft = state["conversation"].booking
        language = intent_result.language

        branch = (
            self._resolver.resolve_branch(intent_result.branch_name)
            if intent_result.branch_name
            else self._known(self._directory.get_branch, draft.branch_id)
        )
        if intent_result.specialty_name:
            specialty = self._resolver.resolve_specialty(intent_result.specialty_name)
        elif intent_result.doctor_name:
            # A named doctor defines the specialty; an earlier suggestion
            # must not filter that doctor out.
            specialty = EntityResolution.from_matches(None, [])
        else:
            specialty = self._known(self._directory.get_specialty, draft.specialty_id)

        resolved_branch = branch.value
        resolved_specialty = specialty.value
        if intent_result.doctor_name:
            doctor = self._resolver.resolve_doctor(
                intent_result.doctor_name,
                branch_id=resolved_branch.id if resolved_branch else None,
                specialty_id=resolved_specialty.id if resolved_specialty else None,
            )
        else:
            doctor = self._draft_doctor(draft, resolved_branch, resolved_specialty)
        resolved_doctor = doctor.value

        new_draft = BookingDraft(
            branch_id=resolved_branch.id if resolved_branch else None,
            specialty_id=(
                resolved_specialty.id
                if resolved_specialty
                else resolved_doctor.specialty_id
                if resolved_doctor
                else None
            ),
            doctor_id=resolved_doctor.id if resolved_doctor else None,
        )

        if resolved_branch is None:
            return self._resolution_clarification(
                action=ActionName.BOOK_APPOINTMENT,
                field="branch",
                status=branch.status,
                language=language,
                candidates=self._booking_branch_options(
                    branch, doctor, resolved_specialty
                ),
            ), new_draft

        if specialty.status in {
            ResolutionStatus.NOT_FOUND,
            ResolutionStatus.AMBIGUOUS,
        }:
            return self._resolution_clarification(
                action=ActionName.BOOK_APPOINTMENT,
                field="specialty",
                status=specialty.status,
                language=language,
                candidates=(
                    list(specialty.matches)
                    or self._directory.list_specialties(resolved_branch.id)
                ),
            ), new_draft

        if resolved_doctor is None:
            candidates = list(doctor.matches) or self._directory.list_doctors(
                branch_id=resolved_branch.id,
                specialty_id=resolved_specialty.id if resolved_specialty else None,
            )
            if doctor.status is ResolutionStatus.MISSING and candidates:
                return self._doctor_question(
                    language, resolved_branch, resolved_specialty, candidates
                ), (
                    # One doctor: remember them, so "yes" confirms the booking.
                    new_draft.model_copy(update={"doctor_id": candidates[0].id})
                    if len(candidates) == 1
                    else new_draft
                )
            return self._resolution_clarification(
                action=ActionName.BOOK_APPOINTMENT,
                field="doctor",
                status=doctor.status,
                language=language,
                candidates=candidates,
            ), new_draft

        details = self._directory.get_booking_details(
            resolved_doctor.id,
            resolved_branch.id,
        )
        response = ActionResponse(
            action=ActionName.BOOK_APPOINTMENT,
            status=ActionStatus.READY,
            data=BookingData(**details.model_dump()),
        )
        return response, BookingDraft()

    def _doctor_question(
        self,
        language: Language,
        branch: Branch,
        specialty: Specialty | None,
        candidates: Sequence[Doctor],
    ) -> ActionResponse:
        """Ask for the doctor, saying which branch and specialty are assumed.

        The branch may come from an earlier turn ("doctors in Cairo"), so the
        question names it and says another branch is possible.
        """
        arabic = language is Language.ARABIC
        branch_name = branch.name.ar if arabic else branch.name.en
        specialty_name = (
            (specialty.name.ar if arabic else specialty.name.en) if specialty else None
        )
        names = ("، " if arabic else ", ").join(
            doctor.name.ar if arabic else doctor.name.en for doctor in candidates
        )
        if len(candidates) == 1:
            question = self._text(
                language,
                en=(
                    f"Our {specialty_name + ' ' if specialty_name else ''}doctor at "
                    f"{branch_name} is {names}. Shall I book this appointment? "
                    "You can also name another branch."
                ),
                ar=(
                    f"الطبيب المتاح{' في تخصص ' + specialty_name if specialty_name else ''} "
                    f"في {branch_name}: {names}. هل أحجز لك هذا الموعد؟ "
                    "يمكنك أيضًا اختيار فرع آخر."
                ),
            )
        else:
            question = self._text(
                language,
                en=(
                    f"Which {specialty_name + ' ' if specialty_name else ''}doctor at "
                    f"{branch_name} would you prefer: {names}?"
                ),
                ar=(
                    f"أي طبيب{' في تخصص ' + specialty_name if specialty_name else ''} "
                    f"في {branch_name} تفضل: {names}؟"
                ),
            )
        return ActionResponse(
            action=ActionName.BOOK_APPOINTMENT,
            status=ActionStatus.NEEDS_CLARIFICATION,
            missing_fields=["doctor"],
            question=question,
            options=[
                ClarificationOption(id=doctor.id, name=doctor.name)
                for doctor in candidates
            ],
        )

    @staticmethod
    def _known(getter, entity_id: str | None) -> EntityResolution:
        """Treat an id remembered from an earlier turn as already resolved."""
        if entity_id is None:
            return EntityResolution.from_matches(None, [])
        try:
            entity = getter(entity_id)
        except EntityNotFoundError:
            return EntityResolution.from_matches(None, [])
        return EntityResolution(
            query=entity_id,
            status=ResolutionStatus.RESOLVED,
            matches=(entity,),
        )

    def _draft_doctor(
        self,
        draft: BookingDraft,
        branch: Branch | None,
        specialty: Specialty | None,
    ) -> EntityResolution[Doctor]:
        """Reuse the remembered doctor only if they still fit the request."""
        resolution = self._known(self._directory.get_doctor, draft.doctor_id)
        doctor = resolution.value
        if doctor is None:
            return resolution
        if branch is not None and branch.id not in doctor.branch_ids:
            return EntityResolution.from_matches(None, [])
        if specialty is not None and doctor.specialty_id != specialty.id:
            return EntityResolution.from_matches(None, [])
        return resolution

    def _booking_branch_options(
        self,
        branch: EntityResolution[Branch],
        doctor: EntityResolution[Doctor],
        specialty: Specialty | None,
    ) -> list[Branch]:
        """Offer only branches where the requested doctor or specialty exists."""
        if branch.matches:
            return list(branch.matches)

        branches = self._directory.list_branches()
        if doctor.matches:
            branch_ids = {
                branch_id
                for candidate in doctor.matches
                for branch_id in candidate.branch_ids
            }
            return [item for item in branches if item.id in branch_ids]
        if specialty is not None:
            return [item for item in branches if specialty.id in item.specialty_ids]
        return branches

    def _unknown_action(self, state: ChatState) -> ActionResponse:
        return ActionResponse(
            action=ActionName.UNKNOWN,
            status=ActionStatus.NEEDS_CLARIFICATION,
            missing_fields=["intent"],
            question=self._text(
                state["intent_result"].language,
                en="Could you clarify what you would like me to help with?",
                ar="هل يمكنك توضيح ما الذي ترغب في المساعدة بشأنه؟",
            ),
        )

    def _save_history(self, state: ChatState) -> dict:
        request = state["request"]
        response = state["response"]
        self._session_store.append_message(
            request.session_id,
            ChatRole.USER,
            request.message,
        )
        assistant_content = (
            response.answer
            if isinstance(response, (MedicalResponse, MessageResponse))
            else response.model_dump_json()
        )
        self._session_store.append_message(
            request.session_id,
            ChatRole.ASSISTANT,
            assistant_content,
        )
        self._session_store.save_state(
            request.session_id,
            self._next_conversation_state(state),
        )
        return {}

    @staticmethod
    def _next_conversation_state(state: ChatState) -> ConversationState:
        """Decide what the next turn should remember from this one."""
        conversation = state["conversation"]
        response = state["response"]
        booking = conversation.booking

        if state["triage"].level is TriageLevel.EMERGENCY:
            return ConversationState()

        if isinstance(response, MedicalResponse):
            if response.suggested_specialty_id is not None:
                booking = booking.model_copy(
                    update={
                        "specialty_id": response.suggested_specialty_id,
                        "doctor_id": None,
                    }
                )
            return ConversationState(booking=booking, booking_offered=True)

        if state.get("declined_booking"):
            # Keep branch and specialty for "then Alexandria", drop the doctor.
            return ConversationState(booking=booking.model_copy(update={"doctor_id": None}))

        if isinstance(response, MessageResponse):
            if state["intent_result"].intent is Intent.UNKNOWN:
                # The model was unavailable: keep any half-finished booking.
                return conversation
            return ConversationState(booking=booking)

        if response.action is ActionName.BOOK_APPOINTMENT:
            if response.status is ActionStatus.READY:
                return ConversationState()
            return ConversationState(
                booking=state.get("booking_draft", booking),
                pending_action=ActionName.BOOK_APPOINTMENT,
            )

        if response.status is ActionStatus.NEEDS_CLARIFICATION:
            return ConversationState(booking=booking, pending_action=response.action)

        # Remember what the user just looked at: "book with Dr. Layla" after
        # listing Riyadh cardiologists should not ask for the branch again.
        data = response.data
        updates = {}
        if isinstance(data, (DoctorsData, SpecialtiesData)) and data.branch:
            updates["branch_id"] = data.branch.id
        if isinstance(data, DoctorsData) and data.specialty:
            updates["specialty_id"] = data.specialty.id
        if isinstance(data, DoctorsData) and len(data.doctors) == 1:
            updates["doctor_id"] = data.doctors[0].id
        return ConversationState(booking=booking.model_copy(update=updates))

    def _resolution_clarification(
        self,
        *,
        action: ActionName,
        field: str,
        status: ResolutionStatus,
        language: Language,
        candidates: Sequence[Branch | Specialty | Doctor],
    ) -> ActionResponse:
        field_labels = {
            "branch": ("branch", "الفرع"),
            "specialty": ("specialty", "التخصص"),
            "doctor": ("doctor", "الطبيب"),
            "intent": ("request", "الطلب"),
        }
        field_en, field_ar = field_labels.get(field, (field, field))
        separator = "، " if language is Language.ARABIC else ", "
        names = separator.join(
            candidate.name.ar if language is Language.ARABIC else candidate.name.en
            for candidate in candidates
        )

        if status is ResolutionStatus.AMBIGUOUS:
            question = self._text(
                language,
                en=f"Which {field_en} did you mean: {names}?",
                ar=f"أي {field_ar} تقصد: {names}؟",
            )
        elif status is ResolutionStatus.MISSING:
            question = self._text(
                language,
                en=f"Which {field_en} would you prefer"
                + (f": {names}?" if names else "?"),
                ar=f"ما هو {field_ar} الذي تفضله" + (f": {names}؟" if names else "؟"),
            )
        else:
            question = self._text(
                language,
                en=f"I could not find that {field_en}."
                + (f" Available options: {names}." if names else " Could you choose another?"),
                ar=f"لم أتمكن من العثور على {field_ar}."
                + (f" الخيارات المتاحة: {names}." if names else " هل يمكنك اختيار واحد آخر؟"),
            )

        return ActionResponse(
            action=action,
            status=ActionStatus.NEEDS_CLARIFICATION,
            missing_fields=[field],
            question=question,
            options=[
                ClarificationOption(id=candidate.id, name=candidate.name)
                for candidate in candidates
            ],
        )

    @staticmethod
    def _unavailable_response(language: Language) -> MessageResponse:
        answer = ChatWorkflow._text(
            language,
            en=(
                "Sorry, I'm having trouble understanding requests right now. "
                "Please try again in a moment. If this is an emergency, call "
                "123 in Egypt or 997 in Saudi Arabia."
            ),
            ar=(
                "عذرًا، أواجه صعوبة في فهم الطلبات حاليًا. يرجى المحاولة بعد "
                "قليل. إذا كانت حالة طارئة، اتصل بالرقم 123 في مصر أو 997 في "
                "السعودية."
            ),
        )
        return MessageResponse(language=language, answer=answer)

    @staticmethod
    def _passage_fallback_response(
        language: Language,
        passage: RetrievedPassage,
    ) -> MedicalResponse:
        """Answer with approved passage text when generation is unavailable."""
        intro = ChatWorkflow._text(
            language,
            en=f"Here is our general guidance on {passage.topic}:",
            ar=f"إليك إرشاداتنا العامة حول {passage.topic}:",
        )
        return MedicalResponse(
            language=language,
            answer=f"{intro} {passage.content}",
            urgency=Urgency.ROUTINE,
            suggested_specialty_id=passage.recommended_specialty_id,
            sources=[passage.id],
        )

    @staticmethod
    def _no_context_response(language: Language) -> MedicalResponse:
        answer = ChatWorkflow._text(
            language,
            en=(
                "I do not have enough approved medical information to answer "
                "that safely. Please consult a qualified clinician."
            ),
            ar=(
                "لا تتوفر لدي معلومات طبية معتمدة كافية للإجابة بأمان. "
                "يرجى مراجعة طبيب مؤهل."
            ),
        )
        return MedicalResponse(
            language=language,
            answer=answer,
            urgency=Urgency.ROUTINE,
            suggested_specialty_id="specialty_general_medicine",
            sources=[],
        )

    @staticmethod
    def _text(language: Language, *, en: str, ar: str) -> str:
        return ar if language is Language.ARABIC else en

