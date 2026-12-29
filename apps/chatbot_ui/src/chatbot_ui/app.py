import json
import re

import streamlit as st
import requests
from chatbot_ui.core.config import config
import uuid


st.set_page_config(
    page_title="Ecommerce Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

def get_session_id():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    return st.session_state.session_id

thread_id:str = get_session_id()

def api_call(method, url, **kwargs):

    def _show_error_popup(message):
        """Show error message as a popup in the top-right corner."""
        st.session_state["error_popup"] = {
            "visible": True,
            "message": message,
        }

    try:
        response = getattr(requests, method)(url, **kwargs)

        try:
            response_data = response.json()
        except requests.exceptions.JSONDecodeError:
            return False, {"message": "Invalid response format from server"}

        if not response.ok:
            detail = response_data.get("detail", response_data.get("message")) if isinstance(response_data, dict) else None
            return False, {"message": str(detail or f"API request failed (HTTP {response.status_code})")}

        if not isinstance(response_data, dict) or not isinstance(response_data.get("message"), str):
            return False, {"message": "The API response is missing an answer."}

        return True, response_data

    except requests.exceptions.ConnectionError:
        _show_error_popup("Connection error. Please check your network connection.")
        return False, {"message": "Connection error"}
    except requests.exceptions.Timeout:
        _show_error_popup("The request timed out. Please try again later.")
        return False, {"message": "Request timeout"}
    except Exception as e:
        _show_error_popup(f"An unexpected error occurred: {str(e)}")
        return False, {"message": str(e)}

def api_call_stream(method, url, **kwargs):

    def _show_error_popup(message):
        """Show error message as a popup in the top-right corner."""
        st.session_state["error_popup"] = {
            "visible": True,
            "message": message,
        }

    try:
        response = getattr(requests, method)(url, **kwargs)

        if not response.ok:
            try:
                response_data = response.json()
            except requests.exceptions.JSONDecodeError:
                response_data = None
            detail = response_data.get("detail", response_data.get("message")) if isinstance(response_data, dict) else None
            return False, {"message": str(detail or f"API request failed (HTTP {response.status_code})")}

        return response.iter_lines()

    except requests.exceptions.ConnectionError:
        _show_error_popup("Connection error. Please check your network connection.")
        return False, {"message": "Connection error"}
    except requests.exceptions.Timeout:
        _show_error_popup("The request timed out. Please try again later.")
        return False, {"message": "Request timeout"}
    except Exception as e:
        _show_error_popup(f"An unexpected error occurred: {str(e)}")
        return False, {"message": str(e)}

def submit_feedback(feedback_type=None, feedback_text=""):
    """Submit feedback to the API endpoint"""

    def _feedback_score(feedback_type):
        if feedback_type == "positive":
            return 1
        elif feedback_type == "negative":
            return 0
        else:
            return None 
    
    feedback_data = {
        "feedback_score": _feedback_score(feedback_type),
        "feedback_text": feedback_text,
        "trace_id": st.session_state.trace_id,
        "feedback_source_type": "api"
    }
    
    status, response = api_call("post", f"{config.API_URL}/submit_feedback", json=feedback_data)
    return status, response

def fetch_shopping_cart(user_id: str, cart_id: str):
    """Fetch current shopping cart items from the API."""
    try:
        response = requests.get(
            f"{config.API_URL.rstrip('/')}/cart/{user_id}/{cart_id}",
            timeout=30,
        )
        if response.ok:
            data = response.json()
            return data.get("items", [])
    except Exception:
        pass
    return st.session_state.get("shopping_cart", [])


def remove_cart_item(user_id: str, cart_id: str, product_id: str):
    """Remove an item from the shopping cart via the API."""
    try:
        response = requests.delete(
            f"{config.API_URL.rstrip('/')}/cart/{user_id}/{cart_id}/{product_id}",
            timeout=30,
        )
        return response.ok
    except Exception:
        return False


def _clean_image_url(image_url: str | None) -> str | None:
    if not image_url:
        return None
    markdown_link = re.fullmatch(r"\[[^\]]+\]\((https?://[^)]+)\)", image_url)
    return markdown_link.group(1) if markdown_link else image_url


if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! How can I assist you today?"}]


if "used_context" not in st.session_state:
    st.session_state.used_context = []

if "shopping_cart" not in st.session_state:
    st.session_state.shopping_cart = []

if "trace_id" not in st.session_state:
    st.session_state.trace_id = None

# Initialize feedback states (simplified)
if "latest_feedback" not in st.session_state:
    st.session_state.latest_feedback = None

if "show_feedback_box" not in st.session_state:
    st.session_state.show_feedback_box = False

if "feedback_submission_status" not in st.session_state:
    st.session_state.feedback_submission_status = None

if prompt := st.chat_input("Hello! How can I assist you today?"):
    st.session_state.messages.append({"role": "user", "content": prompt, "thread_id": thread_id})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        message_placeholder = st.empty()
        stream = api_call_stream(
            "post",
            f"{config.API_URL.rstrip('/')}/agent/",
            json={
                "query": prompt,
                "thread_id": thread_id,
                "user_id": thread_id,
                "cart_id": thread_id,
            },
            stream=True,
            headers={"Accept": "text/event-stream"},
            timeout=120,
        )

        if isinstance(stream, tuple):
            _, error_data = stream
            answer = error_data.get("message", "Unable to get a response from the assistant.")
            st.session_state.messages.append({"role": "assistant", "content": answer})
            status_placeholder.empty()
            message_placeholder.markdown(answer)
        else:
            answer = None
            try:
                for line in stream:
                    if not line:
                        continue
                    line_text = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line
                    if not line_text.startswith("data: "):
                        continue

                    data = line_text[6:].strip()
                    try:
                        output = json.loads(data)
                    except json.JSONDecodeError:
                        status_placeholder.markdown(f"*{data}*")
                        continue

                    if output.get("type") == "final_answer":
                        result = output.get("data", {})
                        answer = result.get("answer")
                        if not isinstance(answer, str):
                            answer = "The assistant returned an invalid response. Please try again."
                        st.session_state.used_context = result.get("used_context", [])
                        if "shopping_cart" in result:
                            st.session_state.shopping_cart = result.get("shopping_cart", [])
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                        st.session_state.trace_id = result.get("trace_id")
                        st.session_state.latest_feedback = None
                        st.session_state.show_feedback_box = False
                        st.session_state.feedback_submission_status = None
                        message_placeholder.markdown(answer)
                        break
            except requests.exceptions.RequestException as error:
                answer = f"The response stream was interrupted: {error}"
                st.session_state.messages.append({"role": "assistant", "content": answer})
                message_placeholder.markdown(answer)

            status_placeholder.empty()
            if answer is None:
                answer = "The response stream ended before the assistant returned an answer. Please try again."
                st.session_state.messages.append({"role": "assistant", "content": answer})
                message_placeholder.markdown(answer)

    st.rerun()


with st.sidebar:
    cart_count = sum(item.get("quantity", 0) for item in st.session_state.shopping_cart)
    cart_label = f"🛒 Shopping Cart ({cart_count})" if cart_count else "🛒 Shopping Cart"
    suggestions_tab, cart_tab = st.tabs(["🔍 Suggestions", cart_label])

    with suggestions_tab:
        if st.session_state.used_context:
            for item in st.session_state.used_context:
                st.caption(item.get("description", "No description"))
                image_url = _clean_image_url(item.get("image_url"))
                if image_url:
                    st.image(image_url, width=250)
                price = item.get("price")
                st.caption(f"Price: {price} USD" if price is not None else "Price unavailable")
                st.divider()
        else:
            st.info("No suggestions yet")

    with cart_tab:
        if st.button("Refresh Cart", key="refresh_cart_btn"):
            st.session_state.shopping_cart = fetch_shopping_cart(thread_id, thread_id)
            st.rerun()

        if st.session_state.shopping_cart:
            total = 0.0
            for item in st.session_state.shopping_cart:
                product_id = item.get("product_id", "Unknown")
                quantity = item.get("quantity", 0)
                price = item.get("price")
                currency = item.get("currency", "USD")
                line_total = item.get("total_price")
                if line_total is not None:
                    total += float(line_total)

                st.markdown(f"**{product_id}**")
                image_url = _clean_image_url(item.get("image_url"))
                if image_url:
                    st.image(image_url, width=180)
                price_str = f"{float(price):.2f} {currency}" if price is not None else "N/A"
                total_str = f"{float(line_total):.2f} {currency}" if line_total is not None else "N/A"
                st.caption(f"Qty: {quantity} · Unit: {price_str} · Total: {total_str}")
                if st.button("Remove", key=f"remove_cart_{product_id}"):
                    if remove_cart_item(thread_id, thread_id, product_id):
                        st.session_state.shopping_cart = fetch_shopping_cart(thread_id, thread_id)
                        st.rerun()
                    else:
                        st.error("Failed to remove item.")
                st.divider()
            st.markdown(f"**Cart Total:** {total:.2f} USD")
        else:
            st.info("Your shopping cart is empty")

for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Add feedback buttons only for the latest assistant message (excluding the initial greeting)
        is_latest_assistant = (
            message["role"] == "assistant" and 
            idx == len(st.session_state.messages) - 1 and 
            idx > 0
        )
        
        if is_latest_assistant:
            # Use Streamlit's built-in feedback component
            feedback_key = f"feedback_{len(st.session_state.messages)}"
            feedback_result = st.feedback("thumbs", key=feedback_key)
            
            # Handle feedback selection
            if feedback_result is not None:
                feedback_type = "positive" if feedback_result == 1 else "negative"
                
                # Only submit if this is a new/different feedback
                if st.session_state.latest_feedback != feedback_type:
                    with st.spinner("Submitting feedback..."):
                        status, response = submit_feedback(feedback_type=feedback_type)
                        if status:
                            st.session_state.latest_feedback = feedback_type
                            st.session_state.feedback_submission_status = "success"
                            st.session_state.show_feedback_box = (feedback_type == "negative")
                        else:
                            st.session_state.feedback_submission_status = "error"
                            st.error("Failed to submit feedback. Please try again.")
                    st.rerun()
            
            # Show feedback status message
            if st.session_state.latest_feedback and st.session_state.feedback_submission_status == "success":
                if st.session_state.latest_feedback == "positive":
                    st.success("✅ Thank you for your positive feedback!")
                elif st.session_state.latest_feedback == "negative" and not st.session_state.show_feedback_box:
                    st.success("✅ Thank you for your feedback!")
            elif st.session_state.feedback_submission_status == "error":
                st.error("❌ Failed to submit feedback. Please try again.")
            
            # Show feedback text box if thumbs down was pressed
            if st.session_state.show_feedback_box:
                st.markdown("**Want to tell us more? (Optional)**")
                st.caption("Your negative feedback has already been recorded. You can optionally provide additional details below.")
                
                # Text area for detailed feedback
                feedback_text = st.text_area(
                    "Additional feedback (optional)",
                    key=f"feedback_text_{len(st.session_state.messages)}",
                    placeholder="Please describe what was wrong with this response...",
                    height=100
                )
                
                # Send additional feedback button
                col_send, col_spacer, col_close = st.columns([3, 5, 2])
                with col_send:
                    if st.button("Send Additional Details", key=f"send_additional_{len(st.session_state.messages)}"):
                        if feedback_text.strip():  # Only send if there's actual text
                            with st.spinner("Submitting additional feedback..."):
                                status, response = submit_feedback(feedback_text=feedback_text)
                                if status:
                                    st.success("✅ Thank you! Your additional feedback has been recorded.")
                                    st.session_state.show_feedback_box = False
                                else:
                                    st.error("❌ Failed to submit additional feedback. Please try again.")
                        else:
                            st.warning("Please enter some feedback text before submitting.")
                        st.rerun()
                
                with col_close:
                    if st.button("Close", key=f"close_feedback_{len(st.session_state.messages)}"):
                        st.session_state.show_feedback_box = False
                        st.rerun()
