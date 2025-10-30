import os
import json
import re
import uuid
import uvicorn
from typing import Dict, Any, Optional, List
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from motor.motor_asyncio import AsyncIOMotorClient
from google import genai
from dotenv import load_dotenv
from pyngrok import ngrok

load_dotenv()


class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    user_input: str = Field(..., description="User's message text")
    session_id: Optional[str] = Field(None, description="Session ID for context tracking")


class ChatResponse(BaseModel):
    """Response model for chat endpoint"""
    reply: str = Field(..., description="Bot's response message")
    intent: str = Field(..., description="Detected intent from user input")
    confidence: float = Field(..., description="Confidence score of intent detection")
    session_id: str = Field(..., description="Session ID for tracking conversation")


class GeminiIntentResponse(BaseModel):
    """Model for Gemini API response parsing"""
    intent: str
    confidence: float
    entities: Dict[str, Any] = Field(default_factory=dict)
    missing_info: List[str] = Field(default_factory=list)


class UserContext(BaseModel):
    """Model for maintaining user session context"""
    session_id: str
    degree_level: Optional[str] = None
    field: Optional[str] = None
    marks_or_cgpa: Optional[float] = None
    previous_degree: Optional[str] = None
    conversation_history: List[Dict[str, str]] = Field(default_factory=list)
    last_intent: Optional[str] = None


class FuzzyMapper:
    """Utility class for normalizing user input to standardized values"""
    
    DEGREE_MAPPINGS = {
        "bachelors": "UG", "bachelor": "UG", "btech": "UG", "be": "UG", "bsc": "UG", "ba": "UG",
        "undergraduate": "UG", "ug": "UG",
        "masters": "PG", "master": "PG", "mtech": "PG", "me": "PG", "msc": "PG", "ma": "PG",
        "postgraduate": "PG", "pg": "PG",
        "phd": "PhD", "doctorate": "PhD", "doctoral": "PhD",
    }
    
    FIELD_MAPPINGS = {
        "computer science": "Computer Science", "cs": "Computer Science", "cse": "Computer Science",
        "it": "Information Technology", "information technology": "Information Technology",
        "ai": "Artificial Intelligence", "artificial intelligence": "Artificial Intelligence",
        "ml": "Machine Learning", "machine learning": "Machine Learning",
        "data science": "Data Science", "ds": "Data Science",
        "ece": "Electronics and Communication", "electronics": "Electronics and Communication",
        "electrical": "Electrical Engineering", "ee": "Electrical Engineering",
        "mechanical": "Mechanical Engineering", "mech": "Mechanical Engineering",
        "civil": "Civil Engineering",
        "biotechnology": "Biotechnology", "biotech": "Biotechnology",
    }
    
    @classmethod
    def normalize_degree(cls, degree_text: str) -> str:
        if not degree_text:
            return ""
        degree_lower = degree_text.lower().strip()
        return cls.DEGREE_MAPPINGS.get(degree_lower, degree_text)
    
    @classmethod
    def normalize_field(cls, field_text: str) -> str:
        if not field_text:
            return ""
        field_lower = field_text.lower().strip()
        return cls.FIELD_MAPPINGS.get(field_lower, field_text.title())
    
    @classmethod
    def normalize_entities(cls, entities: Dict[str, Any]) -> Dict[str, Any]:
        normalized = entities.copy()
        if "degree_level" in normalized and normalized["degree_level"]:
            normalized["degree_level"] = cls.normalize_degree(normalized["degree_level"])
        if "field" in normalized and normalized["field"]:
            normalized["field"] = cls.normalize_field(normalized["field"])
        if "previous_degree" in normalized and normalized["previous_degree"]:
            normalized["previous_degree"] = cls.normalize_degree(normalized["previous_degree"])
        return normalized


class Database:
    """MongoDB database connection manager using Motor async client"""
    
    client: Optional[AsyncIOMotorClient] = None
    database = None
    
    @classmethod
    async def connect_db(cls):
        mongodb_uri = os.getenv("MONGODB_URI")
        if not mongodb_uri:
            print("⚠️  MONGODB_URI not found - database features will be unavailable")
            return
        try:
            cls.client = AsyncIOMotorClient(mongodb_uri)
            cls.database = cls.client.admissions_chatbot
            print("✅ Connected to MongoDB successfully")
        except Exception as e:
            print(f"⚠️  Failed to connect to MongoDB: {e}")
    
    @classmethod
    async def close_db(cls):
        if cls.client:
            cls.client.close()
    
    @classmethod
    def get_database(cls):
        if cls.database is None:
            raise RuntimeError("Database not connected. Call connect_db() first.")
        return cls.database
    
    @classmethod
    async def get_programs_collection(cls):
        db = cls.get_database()
        return db.programs
    
    @classmethod
    async def get_exams_collection(cls):
        db = cls.get_database()
        return db.exams
    
    @classmethod
    async def get_chats_collection(cls):
        db = cls.get_database()
        return db.chats
    
    @classmethod
    async def log_conversation(cls, user_input: str, bot_reply: str, 
                               intent: str, confidence: float, session_id: Optional[str] = None):
        if cls.database is None:
            print("⚠️  Database not connected - skipping conversation logging")
            return
        try:
            chats = await cls.get_chats_collection()
            chat_log = {
                "user_input": user_input,
                "bot_reply": bot_reply,
                "intent": intent,
                "confidence": confidence,
                "timestamp": datetime.utcnow(),
                "session_id": session_id
            }
            await chats.insert_one(chat_log)
        except Exception as e:
            print(f"⚠️  Failed to log conversation: {e}")


class GeminiService:
    """Service for interacting with Gemini API for intent detection and entity extraction"""
    
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            print("⚠️  GEMINI_API_KEY not found - AI features will be unavailable")
            self.client = None
            return
        try:
            self.client = genai.Client(api_key=api_key)
            self.model_name = 'gemini-2.0-flash-exp'
            print("✅ Gemini AI initialized successfully")
        except Exception as e:
            print(f"⚠️  Failed to initialize Gemini: {e}")
            self.client = None
    
    def create_intent_detection_prompt(self, user_input: str, context: Optional[Dict[str, Any]] = None) -> str:
        context_str = ""
        if context:
            context_str = f"""
Previous context:
- Degree Level: {context.get('degree_level', 'Not provided')}
- Field: {context.get('field', 'Not provided')}
- Marks/CGPA: {context.get('marks_or_cgpa', 'Not provided')}
- Previous Degree: {context.get('previous_degree', 'Not provided')}
- Last Intent: {context.get('last_intent', 'None')}
"""
        
        prompt = f"""You are an intelligent chatbot assistant for a university admissions system.

{context_str}

User says: "{user_input}"

STRICT RULES:
1. You MUST respond ONLY with valid JSON format. No extra text.
2. Detect ONE of these 5 intents ONLY:
   - "check_eligibility": User wants to check if they're eligible for programs
   - "program_info": User wants information about specific programs
   - "exam_requirement": User wants to know about entrance exam requirements
   - "greeting": User is greeting (hi, hello, hey)
   - "goodbye": User is saying goodbye (bye, goodbye, see you)

3. Extract these entities if present:
   - degree_level: UG, PG, or PhD (normalize from bachelors, masters, mtech, etc.)
   - field: Field of study (e.g., Computer Science, AI, Mechanical Engineering)
   - marks_or_cgpa: Numeric value (percentage or CGPA)
   - previous_degree: Previous degree level (UG, PG)

4. Provide confidence score (0.0 to 1.0)

5. List missing_info as array of missing required fields:
   - For check_eligibility: needs [degree_level, field, marks_or_cgpa]
   - For program_info: needs [degree_level, field]
   - For exam_requirement: needs [exam name OR degree_level]

6. Use context from previous conversation if available

Response format (JSON ONLY):
{{
  "intent": "check_eligibility",
  "confidence": 0.95,
  "entities": {{
    "degree_level": "PG",
    "field": "Computer Science",
    "marks_or_cgpa": 8.5,
    "previous_degree": "UG"
  }},
  "missing_info": []
}}

Respond with JSON only:"""
        return prompt
    
    async def detect_intent(self, user_input: str, context: Optional[Dict[str, Any]] = None) -> GeminiIntentResponse:
        response_text = ""
        try:
            prompt = self.create_intent_detection_prompt(user_input, context)
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )
            response_text = response.text.strip()
            
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                response_text = json_match.group(0)
            
            parsed_response = json.loads(response_text)
            normalized_entities = FuzzyMapper.normalize_entities(parsed_response.get("entities", {}))
            
            return GeminiIntentResponse(
                intent=parsed_response.get("intent", "greeting"),
                confidence=parsed_response.get("confidence", 0.5),
                entities=normalized_entities,
                missing_info=parsed_response.get("missing_info", [])
            )
        except json.JSONDecodeError as e:
            print(f"❌ JSON parsing error: {e}")
            return GeminiIntentResponse(intent="greeting", confidence=0.3, entities={}, missing_info=[])
        except Exception as e:
            print(f"❌ Gemini API error: {e}")
            return GeminiIntentResponse(intent="greeting", confidence=0.2, entities={}, missing_info=[])


sessions: Dict[str, UserContext] = {}
gemini_service = None


def generate_session_id() -> str:
    return str(uuid.uuid4())


def get_or_create_session(session_id: str = None) -> UserContext:
    if session_id and session_id in sessions:
        return sessions[session_id]
    new_session_id = session_id or generate_session_id()
    new_context = UserContext(session_id=new_session_id)
    sessions[new_session_id] = new_context
    return new_context


def update_context_from_entities(context: UserContext, entities: dict):
    if "degree_level" in entities and entities["degree_level"]:
        context.degree_level = entities["degree_level"]
    if "field" in entities and entities["field"]:
        context.field = entities["field"]
    if "marks_or_cgpa" in entities and entities["marks_or_cgpa"]:
        context.marks_or_cgpa = float(entities["marks_or_cgpa"])
    if "previous_degree" in entities and entities["previous_degree"]:
        context.previous_degree = entities["previous_degree"]


def get_context_dict(context: UserContext) -> dict:
    return {
        "degree_level": context.degree_level,
        "field": context.field,
        "marks_or_cgpa": context.marks_or_cgpa,
        "previous_degree": context.previous_degree,
        "last_intent": context.last_intent
    }


async def handle_check_eligibility(context: UserContext, missing_info: list) -> str:
    if missing_info:
        missing_fields = ", ".join(missing_info)
        return f"To check your eligibility, I need some more information. Please provide: {missing_fields}."
    
    if not context.degree_level or not context.field or context.marks_or_cgpa is None:
        return "To check eligibility, I need your degree level (UG/PG/PhD), field of study, and your marks or CGPA."
    
    programs_collection = await Database.get_programs_collection()
    matching_programs = []
    async for program in programs_collection.find({"degree": context.degree_level, "field": context.field}):
        if context.marks_or_cgpa >= program["cutoff"]:
            matching_programs.append(program)
    
    if not matching_programs:
        return f"Unfortunately, you don't meet the eligibility criteria for {context.degree_level} in {context.field} based on your current marks/CGPA of {context.marks_or_cgpa}. The required cutoff might be higher."
    
    response = f"Great news! Based on your {context.degree_level} interest in {context.field} with {context.marks_or_cgpa} marks/CGPA, you're eligible for:\n\n"
    for i, program in enumerate(matching_programs, 1):
        response += f"{i}. {program['degree']} in {program['field']} at {program['college']}\n"
        response += f"   - Duration: {program['duration']}\n"
        response += f"   - Required Exam: {program['exam']}\n"
        response += f"   - Cutoff: {program['cutoff']}\n\n"
    return response.strip()


async def handle_program_info(context: UserContext, missing_info: list) -> str:
    if missing_info:
        missing_fields = ", ".join(missing_info)
        return f"To provide program information, please tell me: {missing_fields}."
    
    if not context.degree_level or not context.field:
        return "Which program would you like to know about? Please specify the degree level (UG/PG/PhD) and field."
    
    programs_collection = await Database.get_programs_collection()
    programs = []
    async for program in programs_collection.find({"degree": context.degree_level, "field": context.field}):
        programs.append(program)
    
    if not programs:
        return f"Sorry, I couldn't find any {context.degree_level} programs in {context.field} in our database."
    
    response = f"Here's information about {context.degree_level} programs in {context.field}:\n\n"
    for i, program in enumerate(programs, 1):
        response += f"{i}. {program['college']}\n"
        response += f"   - Degree: {program['degree']} in {program['field']}\n"
        response += f"   - Duration: {program['duration']}\n"
        response += f"   - Entrance Exam: {program['exam']}\n"
        response += f"   - Cutoff: {program['cutoff']}\n\n"
    return response.strip()


async def handle_exam_requirement(context: UserContext, entities: dict) -> str:
    exams_collection = await Database.get_exams_collection()
    query = {}
    if context.degree_level:
        query["required_for"] = context.degree_level
    
    exams = []
    async for exam in exams_collection.find(query):
        exams.append(exam)
    
    if not exams:
        return "To provide exam information, please specify which degree level you're interested in (UG/PG/PhD)."
    
    response = "Here are the entrance exam requirements:\n\n"
    for i, exam in enumerate(exams, 1):
        response += f"{i}. {exam['exam_name']}\n"
        response += f"   - Required for: {', '.join(exam['required_for'])}\n"
        response += f"   - Eligibility: {exam['eligibility']}\n"
        response += f"   - Conducted by: {exam['conducted_by']}\n\n"
    return response.strip()


async def handle_greeting() -> str:
    return "Hello! 👋 I'm your admissions assistant. I can help you with:\n- Checking eligibility for programs\n- Getting program information\n- Learning about entrance exam requirements\n\nHow can I assist you today?"


async def handle_goodbye() -> str:
    return "Goodbye! Feel free to come back if you have more questions about admissions. Have a great day! 👋"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global gemini_service
    
    print("🚀 Starting chatbot services...")
    await Database.connect_db()
    gemini_service = GeminiService()
    
    if gemini_service.client:
        print("All services initialized successfully!")
    else:
        print("Server started in limited mode - configure API keys to enable full functionality")
    
    ngrok_token = os.getenv("NGROK_AUTH_TOKEN")
    if ngrok_token:
        ngrok.set_auth_token(ngrok_token)
        public_url = ngrok.connect(5000)
        print(f"\n🌐 Ngrok tunnel opened at: {public_url}")
        print(f"   Access your chatbot at: {public_url}/docs\n")
    
    yield
    
    await Database.close_db()
    ngrok.disconnect_all()
    print("👋 Application shutdown")


app = FastAPI(
    title="Conversational Chatbot API",
    description="FastAPI backend for intelligent chatbot with Gemini AI and MongoDB",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    global gemini_service
    
    if not gemini_service or not gemini_service.client:
        raise HTTPException(
            status_code=503, 
            detail="Chatbot services not fully configured. Please add GEMINI_API_KEY and MONGODB_URI to environment variables."
        )
    
    context = get_or_create_session(request.session_id)
    context_dict = get_context_dict(context)
    gemini_response = await gemini_service.detect_intent(request.user_input, context_dict)
    
    if gemini_response.confidence < 0.7:
        reply = "I'm not sure I understood that correctly. Are you trying to:\n- Check eligibility for a program?\n- Get information about a specific program?\n- Learn about entrance exam requirements?\n\nPlease let me know how I can help!"
        
        await Database.log_conversation(
            user_input=request.user_input,
            bot_reply=reply,
            intent=gemini_response.intent,
            confidence=gemini_response.confidence,
            session_id=context.session_id
        )
        
        return ChatResponse(
            reply=reply,
            intent=gemini_response.intent,
            confidence=gemini_response.confidence,
            session_id=context.session_id
        )
    
    update_context_from_entities(context, gemini_response.entities)
    context.last_intent = gemini_response.intent
    context.conversation_history.append({
        "user": request.user_input,
        "intent": gemini_response.intent
    })
    
    if gemini_response.intent == "check_eligibility":
        reply = await handle_check_eligibility(context, gemini_response.missing_info)
    elif gemini_response.intent == "program_info":
        reply = await handle_program_info(context, gemini_response.missing_info)
    elif gemini_response.intent == "exam_requirement":
        reply = await handle_exam_requirement(context, gemini_response.entities)
    elif gemini_response.intent == "greeting":
        reply = await handle_greeting()
    elif gemini_response.intent == "goodbye":
        reply = await handle_goodbye()
    else:
        reply = "I'm here to help with admissions information. You can ask about program eligibility, program details, or entrance exam requirements."
    
    await Database.log_conversation(
        user_input=request.user_input,
        bot_reply=reply,
        intent=gemini_response.intent,
        confidence=gemini_response.confidence,
        session_id=context.session_id
    )
    
    return ChatResponse(
        reply=reply,
        intent=gemini_response.intent,
        confidence=gemini_response.confidence,
        session_id=context.session_id
    )


@app.get("/")
async def root():
    return {
        "message": "Conversational Chatbot API is running",
        "version": "1.0.0",
        "endpoints": {
            "chat": "/chat (POST)",
            "docs": "/docs",
            "health": "/"
        }
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "database": "connected" if Database.database else "disconnected"}


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=5000, reload=True)
