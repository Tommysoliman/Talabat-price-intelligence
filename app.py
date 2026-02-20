import streamlit as st
import requests
import time
from typing import List, Dict
from io import BytesIO
import pandas as pd
import numpy as np

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager

from sentence_transformers import SentenceTransformer


# =========================
# OLLAMA LLM CALL
# =========================

def ollama_chat(prompt: str, model: str = "llama3") -> str:
    url = "http://localhost:11434/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False}
    response = requests.post(url, json=payload)
    response.raise_for_status()
    return response.json()["response"]


# =========================
# SELENIUM DRIVER
# =========================

def get_driver():
    options = webdriver.ChromeOptions()
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1920,1080")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--start-maximized")

    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()),
        options=options
    )
    return driver


# =========================
# TALABAT SCRAPER
# =========================

def search_talabat(product_name: str) -> List[Dict]:
    driver = get_driver()
    wait = WebDriverWait(driver, 20)
    results = []

    try:
        driver.get("https://www.talabat.com/egypt/restaurants/8039/zamalek-26-july")

        # Search homepage
        search_box = wait.until(
            EC.presence_of_element_located(
                (By.XPATH, "//input[contains(@placeholder,'Search')]")
            )
        )

        search_box.click()
        search_box.send_keys(Keys.CONTROL + "a")
        search_box.send_keys(Keys.DELETE)
        search_box.send_keys(product_name)
        search_box.send_keys(Keys.ENTER)

        time.sleep(5)

        # Wait for restaurants
        wait.until(
            EC.presence_of_element_located(
                (By.CSS_SELECTOR, "div.restaurant-list")
            )
        )

        restaurant_links = driver.find_elements(By.CSS_SELECTOR, "div.restaurant-list a")

        top_5_links = []
        for link in restaurant_links:
            href = link.get_attribute("href")
            if href and "restaurant" in href:
                top_5_links.append(href)
            if len(top_5_links) == 5:
                break

        for restaurant_url in top_5_links:

            driver.get(restaurant_url)
            time.sleep(4)

            try:
                search_inside = wait.until(
                    EC.presence_of_element_located(
                        (By.XPATH, "//input[contains(@placeholder,'Search')]")
                    )
                )

                search_inside.click()
                search_inside.send_keys(Keys.CONTROL + "a")
                search_inside.send_keys(Keys.DELETE)
                search_inside.send_keys(product_name)

                time.sleep(3)

                items = driver.find_elements(By.CSS_SELECTOR, "div.f-15")
                prices = driver.find_elements(By.CSS_SELECTOR, "span.currency")

                count = min(5, len(items), len(prices))

                for i in range(count):
                    raw_price = prices[i].text.strip()

                    numeric_price = float(raw_price.replace(",", ""))

                    results.append({
                        "store": driver.title,
                        "item": items[i].text.strip(),
                        "price": raw_price + " EGP",
                        "price_value": numeric_price
                    })

            except:
                continue

    except Exception as e:
        print("Scraping error:", e)

    driver.quit()
    return results


# =========================
# EMBEDDINGS
# =========================

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


def build_corpus(prices: List[Dict]) -> List[str]:
    return [
        f"Store: {p['store']}. Item: {p['item']}. Price: {p['price']}."
        for p in prices
    ]


def embed_corpus(embedder, corpus: List[str]) -> np.ndarray:
    if not corpus:
        return np.zeros((0, 384))
    return embedder.encode(corpus, show_progress_bar=False)


# =========================
# SMART QUESTION HANDLING
# =========================

def answer_question(prices, question, embedder, corpus_embeddings):

    if not prices:
        return "No data available."

    q_lower = question.lower()

    # Deterministic numeric answers
    if "cheapest" in q_lower or "lowest" in q_lower:
        cheapest = min(prices, key=lambda x: x["price_value"])
        return f"The cheapest item is {cheapest['item']} at {cheapest['price']} from {cheapest['store']}."

    if "expensive" in q_lower or "highest" in q_lower:
        expensive = max(prices, key=lambda x: x["price_value"])
        return f"The most expensive item is {expensive['item']} at {expensive['price']} from {expensive['store']}."

    # Otherwise use embeddings + LLM
    corpus = build_corpus(prices)

    if len(corpus_embeddings) == 0:
        corpus_embeddings = embed_corpus(embedder, corpus)

    q_emb = embedder.encode([question])[0]

    sims = corpus_embeddings @ q_emb / (
        np.linalg.norm(corpus_embeddings, axis=1) *
        np.linalg.norm(q_emb) + 1e-8
    )

    top_idx = np.argsort(sims)[-5:][::-1]
    context = "\n".join([corpus[i] for i in top_idx])

    prompt = f"""
You are a pricing analyst.

Pricing data:
{context}

Question: {question}

Answer clearly and concisely.
"""

    return ollama_chat(prompt)


# =========================
# STREAMLIT UI
# =========================

def main():
    st.set_page_config(page_title="Talabat Price Intelligence", layout="wide")
    st.title("🧃 Talabat Product Price Intelligence + Q&A")

    product = st.text_input("Product name", "frappuccino")
    run_button = st.button("Fetch Prices", type="primary")

    embedder = load_embedder()

    if "prices" not in st.session_state:
        st.session_state["prices"] = []
        st.session_state["embeddings"] = None

    if run_button:
        with st.spinner("Scraping Talabat..."):
            prices = search_talabat(product)
            st.session_state["prices"] = prices

            if prices:
                corpus = build_corpus(prices)
                st.session_state["embeddings"] = embed_corpus(embedder, corpus)
            else:
                st.session_state["embeddings"] = None

    prices = st.session_state["prices"]

    if prices:

        df = pd.DataFrame(prices)

        sort_option = st.selectbox(
            "Sort by",
            ["Price (Low to High)", "Price (High to Low)", "Store"]
        )

        if sort_option == "Price (Low to High)":
            df = df.sort_values("price_value", ascending=True)
        elif sort_option == "Price (High to Low)":
            df = df.sort_values("price_value", ascending=False)
        elif sort_option == "Store":
            df = df.sort_values("store")

        st.dataframe(df.drop(columns=["price_value"]))

        st.subheader("❓ Ask a question")
        question = st.text_input("Your question", "Which item is cheapest?")

        if st.button("Ask"):
            with st.spinner("Thinking..."):
                answer = answer_question(
                    prices,
                    question,
                    embedder,
                    st.session_state["embeddings"]
                    if st.session_state["embeddings"] is not None
                    else np.zeros((0, 384))
                )
            st.markdown("**Answer:**")
            st.write(answer)

    else:
        st.info("Enter a product and click 'Fetch Prices'.")


if __name__ == "__main__":
    main()
