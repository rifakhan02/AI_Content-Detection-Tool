import requests
import streamlit as st

def analyze_text(text: str):
    url = st.secrets["COLAB_API_URL"]  # read from secrets.toml
    print(f"[DeskLib API] Sending text for analysis: {text[:100]}... → {url}")
    try:
        resp = requests.post(url, json={"text": text}, timeout=60)

        if resp.status_code == 200:
            result = resp.json()
            print(f"[DeskLib API] Response received: {result}")
            return result
        else:
            error_msg = f"API call failed with {resp.status_code}"
            print(f"[DeskLib API] {error_msg}")
            return {"error": error_msg}
    except Exception as e:
        print(f"[DeskLib API] Exception occurred: {e}")
        return {"error": str(e)}
