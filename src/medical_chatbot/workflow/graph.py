"""Controlled LangGraph workflow for medical and hospital action requests."""

from collections.abc import Sequence
from typing import Literal, cast

from langgraph.graph import END, START, StateGraph

from medical_chatbot.chat import (
    ActionName,
    ActionResponse,
    ActionStatus,
    BookingData,
    BranchesData,
    ChatRequest,
    ChatResponse,
    ChatRole,
    ClarificationOption,
    DoctorsData,
    InMemorySessionStore,
    Intent,
    Language,
    MedicalResponse,
    SessionStore,
    SpecialtiesData,
    Urgency,
)
from medical_chatbot.domain import Branch, Doctor, Specialty
from medical_chatbot.knowledge import MedicalRetriever
from medical_chatbot.llm import IntentClassifier, MedicalResponder
from medical_chatbot.safety import SafetyTriageResult, SafetyTriageService, TriageLevel
from medical_chatbot.services import (
    EntityNotFoundError,
    HospitalDirectory,
    HospitalEntityResolver,
    ResolutionStatus,
)
from medical_chatbot.services.entity_resolver import EntityResolution
from medical_chatbot.workflow.state import ChatState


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
        resolver: HospitalEntityResolver | None = None,
        session_store: SessionStore | None = None,
    ) -> None:
        self._classifier = classifier
        self._medical_retriever = medical_retriever
        self._medical_responder = medical_responder
        self._directory = directory
        self._safety_triage = safety_triage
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
            },
        )
        builder.add_edge("retrieve_medical_context", "generate_medical_response")
        builder.add_edge("generate_medical_response", "save_history")
        builder.add_edge("handle_action", "save_history")
        builder.add_edge("save_history", END)
        return builder.compile(name="medical-chatbot")

    def _load_history(self, state: ChatState) -> dict:
        request = state["request"]
        return {"history": self._session_store.get_history(request.session_id)}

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
        result = self._classifier.classify(request.message, state["history"])
        return {"intent_result": result}

    @staticmethod
    def _route_intent(state: ChatState) -> Literal["medical", "action"]:
        if state["intent_result"].intent is Intent.MEDICAL_QUESTION:
            return "medical"
        return "action"

    def _retrieve_medical_context(self, state: ChatState) -> dict:
        request = state["request"]
        intent_result = state["intent_result"]
        passages = self._medical_retriever.retrieve(
            request.message,
            intent_result.language,
        )
        return {"passages": passages}

    def _generate_medical_response(self, state: ChatState) -> dict:
        request = state["request"]
        passages = state["passages"]
        if passages:
            response = self._medical_responder.generate(
                request.message,
                state["history"],
                passages,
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
            Intent.BOOK_APPOINTMENT: self._book_appointment,
            Intent.UNKNOWN: self._unknown_action,
        }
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

    def _book_appointment(self, state: ChatState) -> ActionResponse:
        intent_result = state["intent_result"]
        branch = self._resolver.resolve_branch(intent_result.branch_name)
        if branch.status is not ResolutionStatus.RESOLVED:
            return self._resolution_clarification(
                action=ActionName.BOOK_APPOINTMENT,
                field="branch",
                status=branch.status,
                language=intent_result.language,
                candidates=self._booking_branch_options(state, branch),
            )

        resolved_branch = branch.value
        assert resolved_branch is not None
        specialty = self._resolver.resolve_specialty(intent_result.specialty_name)
        if specialty.status in {
            ResolutionStatus.NOT_FOUND,
            ResolutionStatus.AMBIGUOUS,
        }:
            return self._resolution_clarification(
                action=ActionName.BOOK_APPOINTMENT,
                field="specialty",
                status=specialty.status,
                language=intent_result.language,
                candidates=(
                    list(specialty.matches)
                    or self._directory.list_specialties(resolved_branch.id)
                ),
            )

        resolved_specialty = specialty.value
        doctor = self._resolver.resolve_doctor(
            intent_result.doctor_name,
            branch_id=resolved_branch.id,
            specialty_id=resolved_specialty.id if resolved_specialty else None,
        )
        if doctor.status is not ResolutionStatus.RESOLVED:
            return self._resolution_clarification(
                action=ActionName.BOOK_APPOINTMENT,
                field="doctor",
                status=doctor.status,
                language=intent_result.language,
                candidates=list(doctor.matches)
                or self._directory.list_doctors(
                    branch_id=resolved_branch.id,
                    specialty_id=resolved_specialty.id if resolved_specialty else None,
                ),
            )

        resolved_doctor = doctor.value
        assert resolved_doctor is not None
        details = self._directory.get_booking_details(
            resolved_doctor.id,
            resolved_branch.id,
        )
        return ActionResponse(
            action=ActionName.BOOK_APPOINTMENT,
            status=ActionStatus.READY,
            data=BookingData(**details.model_dump()),
        )

    def _booking_branch_options(
        self,
        state: ChatState,
        branch: EntityResolution[Branch],
    ) -> list[Branch]:
        """Offer only branches where the requested doctor or specialty exists."""
        if branch.matches:
            return list(branch.matches)

        intent_result = state["intent_result"]
        branches = self._directory.list_branches()
        if intent_result.doctor_name:
            try:
                doctors = self._directory.find_doctors(intent_result.doctor_name)
            except ValueError:  # e.g. only a title such as "Dr."
                doctors = []
            if doctors:
                branch_ids = {bid for doctor in doctors for bid in doctor.branch_ids}
                return [item for item in branches if item.id in branch_ids]

        specialty = self._resolver.resolve_specialty(intent_result.specialty_name)
        if specialty.value is not None:
            return [
                item for item in branches if specialty.value.id in item.specialty_ids
            ]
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
            if isinstance(response, MedicalResponse)
            else response.model_dump_json()
        )
        self._session_store.append_message(
            request.session_id,
            ChatRole.ASSISTANT,
            assistant_content,
        )
        return {}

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

