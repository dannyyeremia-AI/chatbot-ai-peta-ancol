import os
import base64
import requests
import streamlit as st

from io import BytesIO
from PIL import Image
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage
)

# =====================================================
# CONFIG
# =====================================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


IMAGE_URL = "https://dashboard.ancol.com/storage/file-manager/Interactive%20Maps/Peta%20Ancol%20dan%20Unit.jpg"

st.set_page_config(
    page_title="Chatbot Peta Ancol",
    page_icon="🗺️",
    layout="wide"
)

st.title("🗺️ Chatbot Peta Ancol")

# =====================================================
# LOAD IMAGE FROM URL
# =====================================================

@st.cache_resource
def load_image():

    Image.MAX_IMAGE_PIXELS = None

    response = requests.get(
        IMAGE_URL,
        timeout=60
    )

    response.raise_for_status()

    image = Image.open(
        BytesIO(response.content)
    )

    image.thumbnail(
        (2500, 2500),
        Image.LANCZOS
    )

    return image

def get_text(content):

    if (
        isinstance(content, list)
        and len(content) > 0
        and isinstance(content[0], dict)
        and "text" in content[0]
    ):
        return content[0]["text"]

    return str(content)
# =====================================================
# LOAD LOCAL IMAGE
# =====================================================

def load_local_image():

    Image.MAX_IMAGE_PIXELS = None

    image = Image.open(
        "Map_Ancol.png"
    )

    return image


# =====================================================
# IMAGE TO BASE64
# =====================================================

def image_to_base64(image):

    buffer = BytesIO()

    image.convert("RGB").save(
        buffer,
        format="JPEG"
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


# =====================================================
# GEMINI MODEL
# =====================================================

@st.cache_resource
def get_chat_model():

    return ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3
    )


# =====================================================
# KNOWLEDGE BASE
# =====================================================

@st.cache_resource
def create_knowledge_base():

    image = load_image()

    base64_image = image_to_base64(
        image
    )

    llm = get_chat_model()

    messages = [

        SystemMessage(
            content="""
            Anda adalah analis peta wisata profesional.

            Tugas Anda:

            - Menganalisis peta Ancol.
            - Mengidentifikasi area wisata.
            - Mengidentifikasi nomor lokasi.
            - Mengidentifikasi wahana.
            - Mengidentifikasi fasilitas umum.
            - Menjelaskan hubungan antar area.
            - Membuat knowledge base yang lengkap.
            """
        ),

        HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": """
                    Analisis gambar peta Ancol ini.

                    Ekstrak informasi berikut:

                    1. Nama area utama
                    2. Nomor lokasi
                    3. Nama wahana
                    4. Pantai
                    5. Gedung
                    6. Landmark
                    7. Fasilitas umum
                    8. Hubungan antar lokasi
                    9. Rekomendasi rute
                    10. Ringkasan peta

                    Buat dalam format yang rapi,
                    terstruktur dan mudah dibaca.
                    """
                },
                {
                    "type": "image_url",
                    "image_url": f"data:image/jpeg;base64,{base64_image}"
                }
            ]
        )
    ]

    response = llm.invoke(
        messages
    )

    return get_text(response.content)


# =====================================================
# SESSION
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

# =====================================================
# UI
# =====================================================

col1, col2 = st.columns([1, 1])

with col1:

    try:

        st.image(
            "Map_Ancol.png",
            caption="Peta Kawasan Taman Impian Jaya Ancol",
            use_container_width=True
        )

    except Exception as e:

        st.error(
            f"Gagal memuat gambar lokal: {e}"
        )

with col2:

    st.info(
        "Silakan ajukan pertanyaan tentang peta Ancol pada kolom chat di bawah."
    )

# =====================================================
# CHAT HISTORY
# =====================================================

for msg in st.session_state.messages:

    with st.chat_message(
        msg["role"]
    ):

        st.markdown(
            msg["content"]
        )

# =====================================================
# CHAT INPUT
# =====================================================

question = st.chat_input(
    "Tanyakan sesuatu tentang peta Ancol..."
)

# =====================================================
# CHATBOT
# =====================================================

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Mencari jawaban..."
        ):

            knowledge = create_knowledge_base()

            llm = get_chat_model()

            messages = [

                SystemMessage(
                    content="""
                    Anda adalah asisten wisata Ancol.

                    Jawablah pertanyaan pengguna
                    berdasarkan knowledge base.

                    Jangan membuat informasi
                    yang tidak tersedia.

                    Bila informasi tidak ditemukan,
                    katakan bahwa informasi tersebut
                    tidak terdapat pada peta.
                    """
                ),

                AIMessage(
                    content=knowledge
                ),

                HumanMessage(
                    content=question
                )
            ]

            response = llm.invoke(
                messages
            )

            answer = get_text(
                response.content
                )

            st.markdown(
                answer
            )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )