"""Controlled LangGraph workflow for medical and hospital action requests."""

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
    DoctorsData,
    InMemorySessionStore,
    Intent,
    Language,
    MedicalResponse,
    SessionStore,
    SpecialtiesData,
    Urgency,
)
from medical_chatbot.domain import LocalizedText
from medical_chatbot.knowledge import MedicalRetriever
from medical_chatbot.llm import IntentClassifier, MedicalResponder
from medical_chatbot.services import (
    HospitalDirectory,
    HospitalEntityResolver,
    ResolutionStatus,
)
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
        resolver: HospitalEntityResolver | None = None,
        session_store: SessionStore | None = None,
    ) -> None:
        self._classifier = classifier
        self._medical_retriever = medical_retriever
        self._medical_responder = medical_responder
        self._directory = directory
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
        builder.add_node("classify_intent", self._classify_intent)
        builder.add_node("retrieve_medical_context", self._retrieve_medical_context)
        builder.add_node("generate_medical_response", self._generate_medical_response)
        builder.add_node("handle_action", self._handle_action)
        builder.add_node("save_history", self._save_history)

        builder.add_edge(START, "load_history")
        builder.add_edge("load_history", "classify_intent")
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
        return {"response": response}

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
                candidates=[match.name for match in branch.matches],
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
                    candidates=[match.name for match in resolution.matches],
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
                candidates=[match.name for match in resolution.matches],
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
                candidates=[match.name for match in branch.matches],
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
                candidates=[match.name for match in specialty.matches],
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
                candidates=[match.name for match in doctor.matches],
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
        candidates: list[LocalizedText],
    ) -> ActionResponse:
        field_labels = {
            "branch": ("branch", "الفرع"),
            "specialty": ("specialty", "التخصص"),
            "doctor": ("doctor", "الطبيب"),
            "intent": ("request", "الطلب"),
        }
        field_en, field_ar = field_labels.get(field, (field, field))

        if status is ResolutionStatus.MISSING:
            question = self._text(
                language,
                en=f"Which {field_en} would you prefer?",
                ar=f"ما هو {field_ar} الذي تفضله؟",
            )
        elif status is ResolutionStatus.AMBIGUOUS:
            names = ", ".join(
                candidate.ar if language is Language.ARABIC else candidate.en
                for candidate in candidates
            )
            question = self._text(
                language,
                en=f"Which {field_en} did you mean: {names}?",
                ar=f"أي {field_ar} تقصد: {names}؟",
            )
        else:
            question = self._text(
                language,
                en=f"I could not find that {field_en}. Could you choose another?",
                ar=f"لم أتمكن من العثور على {field_ar}. هل يمكنك اختيار واحد آخر؟",
            )

        return ActionResponse(
            action=action,
            status=ActionStatus.NEEDS_CLARIFICATION,
            missing_fields=[field],
            question=question,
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

