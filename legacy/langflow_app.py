import streamlit as st
import requests
import os
import uuid
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Langflow Configuration
LANGFLOW_TOKEN = os.getenv("LANGFLOW_TOKEN")
LANGFLOW_API_URL = os.getenv("LANGFLOW_API_URL")
LANGFLOW_ORG_ID = os.getenv("LANGFLOW_ORG_ID")

# TWEAKS: You can adjust these if your Langflow components require different inputs
TWEAKS = {
    "ChatInput-jC1vD": {},
    "ParseData-cJD5z": {},
    "Prompt-k1lY5": {},
    "ChatOutput-o0n4J": {},
    "AstraDBTool-S8v6X": {}
}

def run_flow(message: str, api_url: str, output_type: str = "chat", input_type: str = "chat", tweaks: dict = None, application_token: str = None, org_id: str = None) -> dict:
    """
    Run a flow with a given message and optional tweaks.
    """
    payload = {
        "output_type": output_type,
        "input_type": input_type,
        "input_value": message,
    }
    # Add session_id (required by Langflow)
    payload["session_id"] = str(uuid.uuid4())
    
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json"
    }
    if tweaks:
        payload["tweaks"] = tweaks
    if application_token:
        headers["Authorization"] = "Bearer " + application_token
    if org_id:
        headers["X-DataStax-Current-Org"] = org_id
    
    response = requests.post(api_url, json=payload, headers=headers)
    
    try:
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {
            "error": f"Request failed: {str(e)}",
            "status_code": response.status_code,
            "response_text": response.text
        }

# Streamlit UI
st.set_page_config(page_title="Crop Analysis Assistant", page_icon="🌱", layout="centered")

st.title("🌱 Crop Analysis & Fertilizer Guide")
st.markdown("ask questions about crop nutrients, fertilizers, and agricultural practices.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Function to extract text from Langflow response
def extract_message(response: dict) -> str:
    try:
        # Check for explicit error returned by run_flow wrapper
        if "error" in response:
            return f"API Error ({response.get('status_code')}): {response.get('response_text')}\n\nDetails: {response.get('error')}"

        # Navigate the JSON structure common in Langflow responses
        outputs = response.get("outputs", [])
        if outputs:
            outputs_0 = outputs[0].get("outputs", [])
            if outputs_0:
                results = outputs_0[0].get("results", {})
                message = results.get("message", {})
                if "text" in message:
                    return message["text"]
                # Fallback paths depending on Langflow version
                if "data" in message and "text" in message["data"]:
                     return message["data"]["text"]
        return "Error: Could not extract message from response."
    except Exception as e:
        return f"Error parsing response: {str(e)}"

# User input
if prompt := st.chat_input("Ask about fertilizer management..."):
    # Add user message to state
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call Langflow API
    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            try:
                if not LANGFLOW_TOKEN or not LANGFLOW_API_URL:
                    st.error("Please configure LANGFLOW_TOKEN and LANGFLOW_API_URL in .env")
                else:
                    response = run_flow(
                        message=prompt,
                        api_url=LANGFLOW_API_URL,
                        tweaks=TWEAKS,
                        application_token=LANGFLOW_TOKEN,
                        org_id=LANGFLOW_ORG_ID
                    )
                    
                    # Debug: Uncomment to see raw JSON if needed
                    # st.write(response)

                    bot_message = extract_message(response)
                    st.markdown(bot_message)
                    st.session_state.messages.append({"role": "assistant", "content": bot_message})
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")