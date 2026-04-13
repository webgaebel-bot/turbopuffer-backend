"""
Enhanced Streamlit Application - AI Sound & Music Generator
Modern, production-ready UI with professional design
"""
import os
import sys
import json
import logging
import asyncio
from pathlib import Path
from datetime import datetime
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.embedding import create_embedding_generator
from utils.turbopuffer_client import TurbopufferClient
from utils.elevenlabs_client import create_elevenlabs_client, optimize_prompt_from_results
from utils.common import load_environment_variables

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_environment_variables()

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="AI Sound Generator",
    page_icon="audio",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================================
# CUSTOM CSS STYLES - Professional Design
# ============================================================================

st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Header */
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.3rem;
        letter-spacing: -0.02em;
    }
    
    .sub-header {
        font-size: 1rem;
        color: #6b7280;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    /* Cards */
    .card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        border: 1px solid #e5e7eb;
    }
    
    /* Result Cards */
    .result-card {
        background: #f9fafb;
        border-radius: 8px;
        padding: 1.25rem;
        margin: 0.75rem 0;
        border-left: 3px solid #3b82f6;
    }
    
    /* Success Message */
    .success-box {
        background: #10b981;
        color: white;
        padding: 1.25rem;
        border-radius: 8px;
        text-align: center;
        font-weight: 500;
    }
    
    /* Info Box */
    .info-box {
        background: #3b82f6;
        color: white;
        padding: 1rem;
        border-radius: 8px;
    }
    
    /* Metric Card */
    .metric-card {
        background: white;
        border-radius: 8px;
        padding: 1.25rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        border: 1px solid #e5e7eb;
    }
    
    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #3b82f6;
    }
    
    .metric-label {
        font-size: 0.875rem;
        color: #6b7280;
        margin-top: 0.5rem;
    }
    
    /* Tags */
    .tag {
        display: inline-block;
        background: #e0e7ff;
        color: #4f46e5;
        padding: 0.25rem 0.75rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 500;
        margin: 0.25rem;
    }
    
    /* Buttons */
    .stButton > button {
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        border: none;
        background: #3b82f6;
        color: white;
    }
    
    .stButton > button:hover {
        background: #2563eb;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: #f9fafb;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        color: #9ca3af;
        font-size: 0.875rem;
    }
    
    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom Radio */
    .stRadio > div {
        padding: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_embedding_generator():
    """Get or create embedding generator singleton"""
    if 'embedding_generator' not in st.session_state:
        provider = os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
        st.session_state.embedding_generator = create_embedding_generator(provider=provider)
    return st.session_state.embedding_generator


def get_turbopuffer_client():
    """Get or create Turbopuffer client singleton"""
    if 'tp_client' not in st.session_state:
        namespace = os.getenv("TURBOPUFFER_NAMESPACE", "sounds")
        st.session_state.tp_client = TurbopufferClient(namespace=namespace)
    return st.session_state.tp_client


def init_session_state():
    """Initialize session state variables"""
    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'current_result' not in st.session_state:
        st.session_state.current_result = None
    if 'search_in_progress' not in st.session_state:
        st.session_state.search_in_progress = False
    if 'generate_in_progress' not in st.session_state:
        st.session_state.generate_in_progress = False


async def search_sounds_async(query: str, top_k: int = 5):
    """Async search for similar sounds"""
    embedding_generator = get_embedding_generator()
    tp_client = get_turbopuffer_client()
    
    logger.info(f"Searching for: '{query}'")
    
    query_embedding = embedding_generator.generate_embedding(query)
    
    results = await tp_client.search_async(
        vector=query_embedding,
        top_k=top_k
    )
    
    formatted = []
    for i, result in enumerate(results, 1):
        formatted.append({
            "rank": i,
            "id": result.get("id"),
            "score": result.get("score", 0),
            "description": result.get("attributes", {}).get("description", ""),
            "tags": result.get("attributes", {}).get("tags", [])
        })
    
    return formatted


def generate_audio_sync(prompt: str, audio_type: str, duration: float = 30.0):
    """Synchronous audio generation wrapper"""
    client = create_elevenlabs_client()
    
    try:
        if audio_type == "music":
            output_path = client.generate_music(
                prompt=prompt,
                duration_seconds=duration
            )
        else:
            output_path = client.generate_sound_effect(prompt=prompt)
        
        return output_path, None
    except Exception as e:
        return None, str(e)


# ============================================================================
# UI COMPONENTS
# ============================================================================

def render_header():
    """Render the main header"""
    st.markdown('<h1 class="main-header">AI Sound Generator</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Transform text descriptions into audio with AI</p>', unsafe_allow_html=True)


def render_sidebar():
    """Render the settings sidebar"""
    with st.sidebar:
        st.markdown("### Configuration")
        
        audio_type = st.radio(
            "Audio Type",
            options=["auto", "sfx", "music"],
            format_func=lambda x: {
                "auto": "Auto-Detect",
                "sfx": "Sound Effects",
                "music": "Music"
            }[x],
            horizontal=True
        )
        
        st.markdown("---")
        
        top_k = st.slider(
            "Search Results",
            min_value=1,
            max_value=10,
            value=5,
            help="Number of similar sounds to retrieve"
        )
        
        duration = st.slider(
            "Duration (seconds)",
            min_value=5,
            max_value=60,
            value=30,
            step=5,
            help="Audio duration for music generation"
        )
        
        st.markdown("---")
        
        st.markdown("### How It Works")
        st.markdown("""
        1. **Describe** your sound or music
        2. **Search** similar audio using vector similarity
        3. **Optimize** prompt from matches
        4. **Generate** with ElevenLabs AI
        5. **Download** your audio
        """)
        
        return audio_type, top_k, duration


def render_search_section():
    """Render the search input section"""
    col1, col2 = st.columns([4, 1])
    
    with col1:
        query = st.text_input(
            "Describe the sound or music you want:",
            placeholder="e.g., 'peaceful rain on leaves' or 'upbeat jazz music'",
            help="Be descriptive for better results!"
        )
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        generate_button = st.button("Generate Sound", type="primary", use_container_width=True)
    
    return query, generate_button


def render_results_section(search_results, query, audio_type, top_k, duration):
    """Render the results section with search results and audio generation"""
    
    # Query Display
    st.markdown(f"""
    <div class="info-box">
        <strong>Your Query:</strong> "{query}"
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Search Results
    if search_results:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(search_results)}</div>
                <div class="metric-label">Results Found</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            avg_score = sum(r['score'] for r in search_results) / len(search_results)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{avg_score:.1%}</div>
                <div class="metric-label">Avg. Similarity</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            best_score = max(r['score'] for r in search_results)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{best_score:.1%}</div>
                <div class="metric-label">Best Match</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("### Matching Sounds")
        
        for i, result in enumerate(search_results):
            with st.container():
                st.markdown(f"""
                <div class="result-card">
                    <div style="display: flex; justify-content: space-between; align-items: start;">
                        <div>
                            <strong style="color: #3b82f6; font-size: 1.1rem;">Rank #{result['rank']}</strong>
                            <p style="margin: 0.5rem 0; color: #374151; font-size: 1rem;">{result['description']}</p>
                            <div style="margin-top: 0.75rem;">
                                {''.join([f'<span class="tag">{tag}</span>' for tag in result['tags']])}
                            </div>
                        </div>
                        <div style="text-align: right;">
                            <div style="background: #3b82f6; color: white; padding: 0.5rem 1rem; border-radius: 6px; font-weight: 600;">
                                {result['score']:.1%}
                            </div>
                            <div style="color: #6b7280; font-size: 0.75rem; margin-top: 0.25rem;">Similarity</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                st.progress(result['score'], text=f"Relevance Score: {result['score']:.2%}")
                st.markdown("---")
        
        # Optimized Prompt
        st.markdown("### Optimized Generation Prompt")
        
        optimized_prompt = optimize_prompt_from_results(
            query=query,
            search_results=search_results,
            audio_type=audio_type
        )
        
        st.code(optimized_prompt, language="text")
        
        # Audio Type Detection
        if audio_type == "auto":
            detected = "music" if any(
                kw in query.lower() for kw in ["music", "song", "beat", "melody"]
            ) else "sound effect"
            st.success(f"Auto-detected audio type: {detected.upper()}")
        
        st.markdown("---")
        
        # Audio Generation
        st.markdown("### Audio Generation")
        
        if st.button("Generate Audio", type="primary", use_container_width=True):
            st.session_state.generate_in_progress = True
        
        if st.session_state.generate_in_progress:
            with st.spinner("Generating audio... This may take a minute..."):
                audio_path, error = generate_audio_sync(
                    prompt=optimized_prompt,
                    audio_type=audio_type,
                    duration=duration
                )
            
            if error:
                st.error(f"Generation Failed: {error}")
            else:
                st.session_state.generate_in_progress = False
                
                st.markdown("""
                <div class="success-box">
                    Audio Generated Successfully!
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"**File:** `{audio_path}`")
                
                try:
                    with open(audio_path, 'rb') as audio_file:
                        audio_bytes = audio_file.read()
                    
                    st.audio(audio_bytes, format='audio/mp3')
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        with open(audio_path, 'rb') as f:
                            st.download_button(
                                label="Download Audio",
                                data=f,
                                file_name=Path(audio_path).name,
                                mime="audio/mpeg",
                                use_container_width=True
                            )
                    
                    with col2:
                        if st.button("Regenerate", use_container_width=True):
                            st.session_state.generate_in_progress = True
                            st.rerun()
                    
                    # Save to history
                    history_item = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "query": query,
                        "audio_type": audio_type,
                        "duration": duration,
                        "audio_path": audio_path,
                        "search_results": search_results
                    }
                    st.session_state.history.append(history_item)
                    
                except Exception as e:
                    st.warning(f"Could not play audio: {e}")
    else:
        st.warning("No similar sounds found. Try a different query or adjust your search parameters.")


def render_history_section():
    """Render the generation history section"""
    if st.session_state.history:
        with st.expander("Generation History"):
            for i, item in enumerate(reversed(st.session_state.history[-5:])):
                with st.container():
                    st.markdown(f"""
                    <div class="card">
                        <div style="display: flex; justify-content: space-between;">
                            <div>
                                <strong>{item['timestamp']}</strong>
                                <p style="margin: 0.25rem 0;">{item['query']}</p>
                                <span style="color: #6b7280; font-size: 0.875rem;">
                                    {item['audio_type'].upper()} | {item['duration']}s
                                </span>
                            </div>
                            <div>
                                <span style="background: #10b981; color: white; padding: 0.25rem 0.75rem; border-radius: 6px; font-size: 0.75rem;">
                                    Success
                                </span>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)


def render_footer():
    """Render the footer"""
    st.markdown("""
    <div class="footer">
        <p>AI Sound Generator v1.0 | Powered by Turbopuffer + ElevenLabs</p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main application"""
    init_session_state()
    render_header()
    
    audio_type, top_k, duration = render_sidebar()
    
    query, generate_button = render_search_section()
    
    if query and generate_button:
        st.session_state.search_in_progress = True
        
        try:
            with st.spinner("Searching for similar sounds..."):
                search_results = asyncio.run(search_sounds_async(query, top_k))
            
            st.session_state.search_in_progress = False
            
            render_results_section(search_results, query, audio_type, top_k, duration)
            
        except Exception as e:
            st.session_state.search_in_progress = False
            st.error(f"Error: {str(e)}")
            logger.error(f"Pipeline error: {e}", exc_info=True)
    
    render_history_section()
    render_footer()


if __name__ == "__main__":
    main()
