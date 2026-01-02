import streamlit as st
from PIL import Image
import google.generativeai as genai
import json
import re
import pandas as pd
import os
from datetime import datetime

# ==========================================
# 1. KONFIGURASI API & DATABASE LOKAL
# ==========================================
if "GOOGLE_API_KEY" in st.secrets:
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
else:
    st.error("FATAL ERROR: GOOGLE_API_KEY tidak ditemukan di Streamlit Secrets.")
    st.stop() 

ARCHIVE_FILE = "flow_database.csv"

def init_ai():
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
        return [m.name.replace('models/', '') for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
    except Exception: return []

def save_to_archive(data):
    df = pd.DataFrame([data])
    file_exists = os.path.exists(ARCHIVE_FILE)
    df.to_csv(ARCHIVE_FILE, mode='a', header=not file_exists, index=False)

def load_archive():
    if os.path.exists(ARCHIVE_FILE):
        try: return pd.read_csv(ARCHIVE_FILE, on_bad_lines='warn')
        except: return pd.DataFrame()
    return pd.DataFrame()

# ==========================================
# 2. AI VISION ENGINE (FLOWCYTO EXPERT 2.0)
# ==========================================
def ask_ai_image(content_list, model_list):
    priority = ['gemini-1.5-flash', 'gemini-1.5-flash-latest', 'gemini-1.5-pro']
    final_queue = [m for m in priority if m in model_list]
    if not final_queue: final_queue = model_list[:1]
    for model_name in final_queue:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(content_list, generation_config={"temperature": 0.1})
            if response: return response, model_name
        except: continue
    raise Exception("Gagal menghubungi AI.")

def analyze_flow_data_dual(files, language, model_list):
    lang_inst = "Bahasa Indonesia" if language == "Bahasa Indonesia" else "English"
    
    # PROMPT TERUPDATE: FLOWCYTO EXPERT HAFIZH LOGIC
    prompt = f"""
    Act as 'Flowcyto Expert Hafizh'. Analyze these BD FacsLyric plots using 4-STEP WORKFLOW:

    1. QC GATING: Check Time plot (stability), FSC-A/H (singlets), and CD45/SSC (population localization).
    2. PHENOTYPE EXTRACTION: Map ALL markers to "Negative", "Dim", "Positive", "Bright". 
       - Use 'Lymphocyte' as MFI anchor (<10^3).
       - A shift >1 log decade from anchor = Positive.
    3. LOGIC ENGINE (INTERNAL):
       - If CD34- & HLA-DR- & Myeloid+ -> Flag APL.
       - If CD41/CD61+ & MPO- -> Flag M7.
       - If CD71/CD235a+ -> Flag M6.
    4. DIAGNOSTIC INTERPRETATION: Synthesis based on WHO 5th Ed and Hematology Update Purwokerto 2025.

    TASK OUTPUT (JSON ONLY):
    - 'phenotype': {{ "MarkerName": "Intensity" }}
    - 'summary': "Technical analysis in {lang_inst} following the 4 steps."
    - 'suggested_dx': "Final Diagnosis"
    """
    
    content = [prompt]
    for f in files: content.append(Image.open(f))
    result, used_model = ask_ai_image(content, model_list)
    try:
        match = re.search(r'\{.*\}', result.text.replace("```json", "").replace("```", "").strip(), re.DOTALL)
        return json.loads(match.group()), used_model
    except:
        return {"phenotype": {}, "summary": str(result.text), "suggested_dx": "Unclassified"}, used_model

# ==========================================
# 3. ALGORITMA DIAGNOSIS (WHO 2022 & CASE-BASED)
# ==========================================
def calculate_diagnosis(markers):
    def is_pos(key): return markers.get(key) in ["Positive", "Bright", "Dim"]
    def get_val(key): return markers.get(key)
    
    scores = {"Myeloid": 0.0, "B-Cell": 0.0, "T-Cell": 0.0}
    flags = []

    # --- A. CRITICAL FLAGS (PRIORITAS TINGGI) ---
    # Suspect APL (M3) Logic: Myeloid+, CD34-, HLA-DR-
    if (is_pos("CD13") or is_pos("CD33")) and get_val("CD34") == "Negative" and get_val("HLA_DR") == "Negative":
        flags.append("🚨 [CRITICAL] SUSPECT APL / M3 - CITO MORFOLOGI!")
    
    # --- B. LINEAGE SCORING (WHO 2022 REFINED) ---
    # Myeloid Score
    if is_pos("MPO"): scores["Myeloid"] += 2.0
    elif is_pos("CD117") or is_pos("CD13") or is_pos("CD33"): scores["Myeloid"] += 1.0
    
    # Monocytic Component (M4/M5 Logic)
    mono_markers = [is_pos("CD14"), is_pos("CD64"), is_pos("CD11b")]
    mono_score = sum(mono_markers)
    if mono_score >= 2: flags.append("💡 [LINEAGE] MONOCYTIC COMPONENT DETECTED")

    # B-Cell Score
    b_support = sum([is_pos("cCD79a"), is_pos("CD22"), is_pos("CD10")])
    if get_val("CD19") == "Bright": scores["B-Cell"] += 2.0 if b_support >= 1 else 1.0
    elif is_pos("CD19"): scores["B-Cell"] += 2.0 if b_support >= 2 else 0.5

    # T-Cell Score
    if is_pos("cCD3") or is_pos("sCD3"): scores["T-Cell"] += 2.0
    if is_pos("CD7") or is_pos("CD5"): scores["T-Cell"] += 0.5
    if is_pos("CD8") and is_pos("CD57"): flags.append("🕵️ [SUSPECT] T-LGL PHENOTYPE")

    # --- C. SPECIALIZED SUBTYPES (FROM PURWOKERTO 2025) ---
    # AML M6 (Pure Erythroid)
    if is_pos("CD71") and is_pos("CD235a"):
        return {"diagnosis": "AML M6 (Pure Erythroid)", "scores": scores, "conf": "High", "flags": flags}
    
    # AML M7 (Megakaryoblastic)
    if (is_pos("CD41") or is_pos("CD61")) and get_val("MPO") == "Negative":
        return {"diagnosis": "AML M7 (Megakaryoblastic)", "scores": scores, "conf": "High", "flags": flags}

    # Plasma Cell Neoplasm
    if is_pos("CD38") and is_pos("CD138"):
        return {"diagnosis": "Plasma Cell Myeloma", "scores": scores, "conf": "High", "flags": flags}

    # --- D. FINAL DECISION ---
    primary = max(scores, key=scores.get)
    active_lineages = [k for k, v in scores.items() if v >= 2.0]
    
    if len(active_lineages) > 1:
        res = f"MPAL ({' & '.join(active_lineages)})"
    elif scores[primary] >= 2.0:
        if primary == "Myeloid":
            res = "AML M4/M5" if mono_score >= 2 else "AML"
        elif primary == "B-Cell": res = "B-ALL"
        else: res = "T-ALL"
    elif is_pos("CD34") or is_pos("HLA_DR"):
        res = "Acute Leukemia (Undifferentiated/AUL)"
    else:
        res = "Non-Diagnostic / Inconclusive"

    return {"diagnosis": res, "scores": scores, "conf": "High" if scores[primary] >= 2.0 else "Low", "flags": flags}

# ==========================================
# 4. UI APLIKASI
# ==========================================
st.set_page_config(page_title="FlowCyto Expert Hafizh", layout="wide")

if 'summary_box' not in st.session_state: st.session_state['summary_box'] = ""
if 'active_models' not in st.session_state: st.session_state['active_models'] = init_ai()

# EKSPANSI MARKER (NEW!)
all_m = ["MPO", "CD117", "CD33", "CD13", "CD14", "CD64", "CD11b", "CD123"]
all_b = ["CD19", "CD10", "cCD79a", "CD22", "CD20", "sIg", "CD200"]
all_o = ["CD34", "HLA_DR", "cCD3", "sCD3", "CD7", "CD5", "CD56", "CD57", "CD38", "CD138"]
all_em = ["CD71", "CD235a", "CD41", "CD61", "CD36"]
all_keys = all_m + all_b + all_o + all_em

with st.sidebar:
    st.markdown("<h1 style='color: #004085;'>FlowCyto Expert</h1>", unsafe_allow_html=True)
    st.markdown(f"<p>by <b>dr. Hafizh Widi, Sp.PK</b></p>", unsafe_allow_html=True) 
    menu = st.radio("Navigasi", ["📝 Analisis Pasien", "🗄️ Database Arsip"])
    report_lang = st.radio("Bahasa Laporan", ["Bahasa Indonesia", "English"])
    
    st.divider()
    with st.expander("📖 WHO Criteria Cheat Sheet"):
        st.markdown("Lineage assigned if Score >= 2.0")
        st.markdown("### 🧬 Myeloid\n* MPO: +2.0\n* Support: +0.5-1.0")
        st.markdown("### 🛡️ B-Cell\n* CD19 Bright + 1: +2.0\n* CD19 Pos + 2: +2.0")
    
    if st.button("🗑️ RESET"): st.session_state.clear(); st.rerun()

if menu == "📝 Analisis Pasien":
    files = st.sidebar.file_uploader("Upload Plots", accept_multiple_files=True)
    patient_id = st.sidebar.text_input("ID Pasien / RM")
    
    col1, col2 = st.columns([1, 1.5])
    with col1:
        if files and st.button("✨ ANALISIS AI ULTIMATE", type="primary"):
            with st.spinner("Analyzing MFI Shifts (Flowcyto Expert Hafizh)..."):
                try:
                    data, model = analyze_flow_data_dual(files, report_lang, st.session_state['active_models'])
                    st.session_state['summary_box'] = str(data.get("summary", ""))
                    st.session_state['ai_suggested_dx'] = str(data.get("suggested_dx", ""))
                    
                    ai_pheno = data.get("phenotype", {})
                    alias_map = {
                        "CYCD79A": "cCD79a", "CCD79A": "cCD79a", "CD79A": "cCD79a",
                        "HLADR": "HLA_DR", "GPA": "CD235a", "CD41A": "CD41", "CD61B": "CD61"
                    }
                    
                    for k, v in ai_pheno.items():
                        clean_k = re.sub(r'[^a-zA-Z0-9]', '', k).upper()
                        target_marker = alias_map.get(clean_k, clean_k)
                        for master_key in all_keys:
                            if master_key.upper().replace("_", "") == target_marker:
                                val_str = str(v).upper()
                                if "BRIGHT" in val_str: f_val = "Bright"
                                elif "POS" in val_str: f_val = "Positive"
                                elif "DIM" in val_str: f_val = "Dim"
                                elif "NEG" in val_str: f_val = "Negative"
                                else: f_val = "⚪ Not Tested"
                                st.session_state[f"s_{master_key}"] = f_val
                    st.rerun()
                except Exception as e: st.error(f"Error AI: {e}")
        
        if files:
            for f in files:
                st.image(f, use_container_width=True)

    with col2:
        st.markdown("## 🔬 Workstation")
        t1, t2 = st.tabs(["Fenotipe", "Diagnosis"])
        with t1:
            st.text_area(f"AI Summary ({report_lang}):", value=str(st.session_state.get('summary_box', '')), height=150)
            c1, c2, c3 = st.columns(3)
            def draw_sliders(marker_list, col, title, icon):
                with col:
                    st.markdown(f"### {icon} {title}")
                    for k in marker_list:
                        sk = f"s_{k}"
                        if sk not in st.session_state: st.session_state[sk] = "⚪ Not Tested"
                        st.select_slider(k, ["⚪ Not Tested", "Negative", "Dim", "Positive", "Bright"], key=sk)
            
            draw_sliders(all_m, c1, "Myeloid/Mono", "🧬")
            draw_sliders(all_b, c2, "B-Cell", "🛡️")
            draw_sliders(all_o + all_em, c3, "T/Rare/Others", "⚔️")

        with t2:
            markers = {k: st.session_state.get(f"s_{k}", "⚪ Not Tested") for k in all_keys}
            res = calculate_diagnosis(markers)
            ai_dx = st.session_state.get('ai_suggested_dx', 'Unclassified')

            # Tampilkan Flags (Peringatan Kritis)
            for flag in res.get('flags', []):
                st.warning(flag)

            st.success(f"**DIAGNOSIS UTAMA:**\n### {res['diagnosis']}")
            
            c_score1, c_score2 = st.columns(2)
            with c_score1:
                st.metric("Confidence Score", res['conf'])
            with c_score2:
                st.write("**Lineage Scores Audit:**")
                st.write(f"M: {res['scores']['Myeloid']} | B: {res['scores']['B-Cell']} | T: {res['scores']['T-Cell']}")
            
            if ai_dx:
                st.info(f"**AI Vision Suggestion:** {ai_dx}")
            
            if st.button("💾 SIMPAN DATA"):
                if patient_id:
                    save_to_archive({
                        "Tanggal": datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 
                        "ID": patient_id, 
                        "Diagnosis": res['diagnosis'],
                        "Validated_By": "dr. Hafizh Widi, Sp.PK"
                    })
                    st.success("Tersimpan secara lokal!")
                else: st.error("ID RM wajib!")

elif menu == "🗄️ Database Arsip":
    st.dataframe(load_archive(), use_container_width=True)