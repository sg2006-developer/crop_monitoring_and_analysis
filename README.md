# Crop Analysis & Fertilizer Guide

A Streamlit app using Langflow and Astra DB to answer agricultural questions.

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Configure secrets (see below)

3. Run locally:
   ```
   streamlit run app.py
   ```

## Secrets Configuration

This app requires the following environment variables:

- `LANGFLOW_TOKEN`: Your Langflow application token
- `LANGFLOW_API_URL`: Langflow API endpoint URL
- `LANGFLOW_ORG_ID`: DataStax Organization ID
- `ASTRA_DB_APPLICATION_TOKEN`: Astra DB token
- `ASTRA_DB_API_ENDPOINT`: Astra DB API endpoint
- `WATSONX_APIKEY`: IBM Watsonx API key
- `WATSONX_PROJECT_ID`: IBM Watsonx project ID
- `WATSONX_URL`: IBM Watsonx URL

For local development, create a `.env` file. For Streamlit Cloud, add these in the app settings under "Secrets".
