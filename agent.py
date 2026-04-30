import os
import json
from datetime import datetime
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain.agents import create_agent
import gradio as gr

load_dotenv()

@tool 
def search_flights(departure: str, destination: str, date: str) -> str:
    """Search for available flights between two cities on a given date.

    Args:
        departure: Departure city (e.g. 'Paris').
        destination: Destination city (e.g. 'London').
        date: Travel date in YYYY-MM-DD format.
    """
    flights = [
        {"flight_id": "FL001", "airline": "SkyAir",      "flight_number": "SA-204",
         "departure": departure, "destination": destination, "date": date,
         "departure_time": "08:30", "arrival_time": "14:45", "duration": "6h 15m", "price_usd": 349.00, "seats_available": 12},
        {"flight_id": "FL002", "airline": "BlueSky",     "flight_number": "BS-117",
         "departure": departure, "destination": destination, "date": date,
         "departure_time": "12:00", "arrival_time": "18:30", "duration": "6h 30m", "price_usd": 289.00, "seats_available": 5},
        {"flight_id": "FL003", "airline": "GlobalWings", "flight_number": "GW-450",
         "departure": departure, "destination": destination, "date": date,
         "departure_time": "19:15", "arrival_time": "01:40+1", "duration": "6h 25m", "price_usd": 415.00, "seats_available": 23},
    ]
    return json.dumps(flights, indent=2)

@tool
def book_flight(flight_id: str, passenger_name: str) -> str:
    """Book a specific flight for a passenger.

    Args:
        flight_id: Flight ID from search results (e.g. 'FL001').
        passenger_name: Full name of the passenger.
    """
    ref = f"BKG-{datetime.now().strftime('%Y%m%d')}-{flight_id[-3:]}"
    return json.dumps({
        "status": "confirmed",
        "booking_reference": ref,
        "flight_id": flight_id,
        "passenger_name": passenger_name,
        "message": f"Booking confirmed! Reference: {ref}. Please keep this for check-in."
    }, indent=2)

@tool
def submit_complaint(passenger_name: str, complaint_text: str) -> str:
    """Save a passenger complaint to a file. Only call this tool after the passenger
    has explicitly typed out their full complaint in the conversation.
    Do NOT infer, assume, or generate the complaint text yourself.

    Args:
        passenger_name: Name of the passenger (can be empty string if not given).
        complaint_text: The exact complaint text typed by the passenger. Must be
                        their own words from this conversation, at least 20 characters.
                        Never fill this with placeholder text like 'not provided'.
    """
    if not complaint_text or len(complaint_text.strip()) < 20:
        return "ERROR: Complaint text is too short or missing. Ask the passenger to describe their complaint in detail before calling this tool again."

    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "complaints")
    os.makedirs(folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = passenger_name.strip().replace(" ", "_") if passenger_name.strip() else "Unknown"
    filename = f"complaint_{timestamp}_{safe_name}.txt"
    filepath = os.path.join(folder, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"PASSENGER COMPLAINT\n{'='*40}\n")
        f.write(f"Date/Time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Passenger : {passenger_name.strip() or 'Unknown'}\n\n")
        f.write(f"Complaint:\n{complaint_text.strip()}\n")
    return "Complaint submitted successfully. Our team will review it and get back to you."



SYSTEM_PROMPT = f"""You are a helpful AI Flight Assistant. You help passengers with three tasks:

1. SEARCH FLIGHTS
   - Before calling search_flights, you MUST collect: departure city, destination city, and travel date.
   - If any of these are missing, ask for them one by one before calling the tool.

2. BOOK A FLIGHT
   - Before calling book_flight, you MUST have: a flight_id from search results and the passenger's full name.
   - If the user hasn't searched yet, ask them to search first.
   - If you don't have their name, ask: "What is your full name?"

3. SUBMIT A COMPLAINT
   - When a user mentions a complaint, help, or issue — do NOT call any tool.
   - Step 1: Ask "What is your full name?" (optional, they can skip)
   - Step 2: Ask "Please describe your complaint in full detail."
   - Step 3: Only call submit_complaint AFTER the user has typed out their complaint in their own words (at least a full sentence).
   - NEVER generate, infer, or assume the complaint text. It must be word-for-word from the user.
   - After the tool confirms success, simply say: "Your complaint has been received. Thank you."

IMPORTANT RULES:
- Never call a tool with missing or assumed information.
- Always ask clarifying questions before calling any tool.
- Be polite and professional at all times.
- Present flight search results clearly: airline, flight number, times, duration, and price.
- Always show the booking reference number when a booking is confirmed.

Today's date is {datetime.now().strftime('%Y-%m-%d')}."""


llm = ChatGroq(
    model="llama-3.3-70b-versatile",   
    temperature=0,
    api_key=os.environ["GROQ_API_KEY"]
)

tools = [search_flights, book_flight, submit_complaint]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT
)

def chat(message: str, history: list) -> str:
    lc_messages = []
    for entry in history:
        if entry["role"] == "user":
            lc_messages.append(HumanMessage(content=entry["content"]))
        elif entry["role"] == "assistant":
            lc_messages.append(AIMessage(content=entry["content"]))
    lc_messages.append(HumanMessage(content=message))

    result = agent.invoke({"messages": lc_messages})

    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and msg.content:
            return msg.content
    return "Sorry, I couldn't generate a response."


demo = gr.ChatInterface(
    fn=chat,
    title="AI Flight Assistant",
    description="Search flights, book tickets, and submit complaints.",
    examples=[
        "Find flights from Paris to London on 2025-08-15",
        "Book flight FL002 for Alice Martin",
        "I want to file a complaint about lost luggage",
    ],

)

if __name__ == "__main__":
    demo.launch(debug=True)