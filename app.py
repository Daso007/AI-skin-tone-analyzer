# app.py

# Import necessary libraries
import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image
import os

# --- Configuration (remains mostly the same) ---
FACE_CASCADE_PATH = 'haarcascade_frontalface_default.xml'

# Define constants for the forehead region percentage within the detected face
FOREHEAD_TOP_OFFSET_PERCENT = 0.05
FOREHEAD_HEIGHT_PERCENT = 0.15
FOREHEAD_WIDTH_REDUCTION_PERCENT = 0.20

# --- NEW HELPER FUNCTION: Classify Undertone ---
# This function will be called within process_image_for_skin_tone
def classify_undertone(average_rgb_values):
    r, g, b = average_rgb_values
    
    # These thresholds are approximate and derived from common skin tone RGB values
    # They can be fine-tuned.
    # A common rule-of-thumb: if R and G are notably higher than B -> Warm.
    # If B is notably higher than R -> Cool. Otherwise -> Neutral.

    # Calculate differences for simple heuristics
    red_minus_blue = r - b
    green_minus_blue = g - b
    red_minus_green = r - g

    # Example 1: Simple RGB comparison for warm/cool (heuristic, can be tricky)
    # This example prefers a robust, widely applicable heuristic from online sources:
    # Warm: If (R > B) AND (G > B by a decent margin OR R and G are similar and higher than B)
    # Cool: If B > R AND B > G significantly
    # Neutral: Otherwise, or if colors are balanced

    if r > b + 25 and g > b + 15: # If Red is significantly more than Blue AND Green is also significantly more than Blue
        return "Warm"
    elif b > r + 15 and b > g + 10: # If Blue is significantly more than Red AND Green
        return "Cool"
    else: # If not clearly warm or cool, it's neutral
        return "Neutral"

# --- Helper Function for processing (updated to include undertone) ---
def process_image_for_skin_tone(input_image):
    results = {}

    gray_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY)

    if not os.path.exists(FACE_CASCADE_PATH):
        st.error(f"Error: Face cascade file not found at {FACE_CASCADE_PATH}")
        return results

    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

    if face_cascade.empty():
        st.error(f"Error: Could not load face cascade from {FACE_CASCADE_PATH}. Please check file integrity.")
        return results

    faces = face_cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    if len(faces) == 0:
        st.write("No faces detected in the image.")
        return results
    else:
        st.write(f"Detected {len(faces)} face(s).")
        image_with_faces = input_image.copy()

        (x, y, w, h) = faces[0]
        st.text(f"DEBUG: Detected Face ROI - x={x}, y={y}, width={w}, height={h}")
        cv2.rectangle(image_with_faces, (x, y), (x+w, y+h), (255, 0, 0), 10) # BLUE box

        face_crop = input_image[y : y+h, x : x+w]

        fh_x1 = int(w * FOREHEAD_WIDTH_REDUCTION_PERCENT)
        fh_y1 = int(h * FOREHEAD_TOP_OFFSET_PERCENT)
        fh_x2 = int(w * (1 - FOREHEAD_WIDTH_REDUCTION_PERCENT))
        fh_y2 = int(h * (FOREHEAD_TOP_OFFSET_PERCENT + FOREHEAD_HEIGHT_PERCENT))

        fh_x1 = max(0, fh_x1)
        fh_y1 = max(0, fh_y1)
        fh_x2 = min(w, fh_x2)
        fh_y2 = min(h, fh_y2)

        skin_region = None

        if fh_x2 <= fh_x1 or fh_y2 <= fh_y1 or (fh_y2 - fh_y1) <= 1 or (fh_x2 - fh_x1) <= 1:
            st.warning("Warning: Forehead region calculation resulted in invalid or too small dimensions. Adjust FOREHEAD_ constants for better results.")
        else:
            skin_region = face_crop[fh_y1 : fh_y2, fh_x1 : fh_x2]
            st.text(f"DEBUG: Skin region (forehead) dimensions: {skin_region.shape}")
            orig_x1_skin = x + fh_x1
            orig_y1_skin = y + fh_y1
            orig_x2_skin = x + fh_x2
            orig_y2_skin = y + fh_y2
            cv2.rectangle(image_with_faces, (orig_x1_skin, orig_y1_skin),
                          (orig_x2_skin, orig_y2_skin), (0, 255, 0), 5) # GREEN box

        if skin_region is not None and skin_region.size > 0 and skin_region.shape[0] > 0 and skin_region.shape[1] > 0:
            average_bgr = np.mean(skin_region, axis=(0, 1))
            average_b = int(round(average_bgr[0]))
            average_g = int(round(average_bgr[1]))
            average_r = int(round(average_bgr[2]))

            results['bgr'] = (average_b, average_g, average_r)
            results['rgb'] = (average_r, average_g, average_b)

            # --- CALL NEW CLASSIFY_UNDERTONE FUNCTION HERE ---
            results['undertone'] = classify_undertone(results['rgb'])
            st.info(f"DEBUG: Classified Undertone (based on RGB): {results['undertone']}") # Debug undertone

            average_bgr_pixel = np.array([[[average_b, average_g, average_r]]], dtype=np.uint8)
            average_hsv_pixel = cv2.cvtColor(average_bgr_pixel, cv2.COLOR_BGR2HSV)
            average_h = int(round(average_hsv_pixel[0,0,0]))
            average_s = int(round(average_hsv_pixel[0,0,1]))
            average_v = int(round(average_hsv_pixel[0,0,2]))

            results['hsv'] = (average_h, average_s, average_v)
            
            color_block = np.zeros((100, 100, 3), dtype=np.uint8)
            color_block[:, :] = (average_b, average_g, average_r)
            results['color_block'] = cv2.cvtColor(color_block, cv2.COLOR_BGR2RGB)

            skin_tone = "Undetermined"
            if 0 <= average_h <= 20 or average_h >= 160:
                if average_v > 190:
                    skin_tone = "Very Light"
                elif average_v > 140:
                    skin_tone = "Light"
                elif average_v > 90:
                    skin_tone = "Medium"
                else:
                    skin_tone = "Dark"
            else:
                skin_tone = "Non-Skin/Unusual Tone (Hue out of typical range)"

            results['skin_tone'] = skin_tone
            
        else:
            st.error("Could not calculate average skin color because the skin region was invalid or empty.")
            
        results['image_with_faces'] = cv2.cvtColor(image_with_faces, cv2.COLOR_BGR2RGB)
        if skin_region is not None and skin_region.size > 0 and skin_region.shape[0] > 0 and skin_region.shape[1] > 0:
            results['skin_region_crop'] = cv2.cvtColor(skin_region, cv2.COLOR_BGR2RGB)
        
    return results

# --- Streamlit App Layout (updated for undertone and recommendations) ---
st.set_page_config(page_title="Skin Tone & Color Preference App", layout="centered")

st.title("💅 Skin Tone & Color Preference Analyzer")
st.write("Upload a close-up facial image to get your estimated skin tone and personalized color recommendations, including undertone analysis.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    uploaded_image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if uploaded_image_bgr is not None:
        st.image(cv2.cvtColor(uploaded_image_bgr, cv2.COLOR_BGR2RGB), caption="Uploaded Image", use_container_width=True) # Changed to use_container_width
        st.write("Processing image...")

        analysis_results = process_image_for_skin_tone(uploaded_image_bgr)

        if 'skin_tone' in analysis_results:
            st.header("✨ Analysis Results")
            
            st.subheader("Detected Skin Color (Averages)")
            if 'bgr' in analysis_results:
                st.write(f"Average Skin Color (BGR): `{analysis_results['bgr']}`")
                st.write(f"Average Skin Color (RGB): `{analysis_results['rgb']}`")
                st.write(f"Average Skin Color (HSV): `{analysis_results['hsv']}`")
            
            if 'color_block' in analysis_results:
                st.image(analysis_results['color_block'], caption="Detected Skin Color", width=100)

            st.subheader("Your Predicted Skin Tone & Undertone")
            
            skin_tone_classified = analysis_results.get('skin_tone', 'N/A')
            undertone_classified = analysis_results.get('undertone', 'N/A')

            st.success(f"### Skin Tone: {skin_tone_classified}")
            st.success(f"### Undertone: {undertone_classified}")

            # --- Step 7 & 8: Enhanced Color Recommendation Logic ---
            st.subheader("🌈 Personalized Color Preferences")
            st.markdown(f"Based on your **{skin_tone_classified}** skin tone with a **{undertone_classified}** undertone, here are some recommendations:")

            # Initialize empty lists for recommended and avoid colors
            recommended_clothing_colors = []
            recommended_makeup_colors = []
            recommended_jewelry_colors = []
            avoid_colors = []

            # First, based on skin lightness (from previous Step 7)
            if skin_tone_classified == "Very Light":
                recommended_clothing_colors.extend(["soft pastels", "light blues", "cool greens", "gentle pinks", "ivory", "light grays"])
                avoid_colors.extend(["harsh blacks", "very bright oranges"])
            elif skin_tone_classified == "Light":
                recommended_clothing_colors.extend(["cool blues", "greens", "purples", "jewel tones", "deep reds", "navy", "charcoal gray"])
                recommended_jewelry_colors.append("silver") # Add early, might be overridden by undertone
            elif skin_tone_classified == "Medium":
                recommended_clothing_colors.extend(["earth tones", "rich browns", "warm reds", "mustard yellow", "peach", "coral", "turquoise", "olive green"])
            elif skin_tone_classified == "Dark":
                recommended_clothing_colors.extend(["rich and vibrant colors", "bright whites", "jewel tones", "deep purples", "fuchsia", "gold", "intense blues", "emerald greens"])
                recommended_jewelry_colors.append("gold") # Add early

            # Then, refine based on undertone (NEW)
            if undertone_classified == "Warm":
                recommended_clothing_colors.extend(["gold", "copper", "bronze", "peach", "coral", "olive green", "cream", "warm browns"])
                recommended_makeup_colors.extend(["gold eyeshadows", "coral lipsticks", "peachy blushes", "bronze highlighters"])
                recommended_jewelry_colors = ["gold", "copper", "brass"] # Override or refine if present
                if "silver" in recommended_jewelry_colors: recommended_jewelry_colors.remove("silver")
                avoid_colors.extend(["icy blues", "silvery grays", "lavenders"])
            elif undertone_classified == "Cool":
                recommended_clothing_colors.extend(["true blue", "emerald green", "deep purple", "rose pink", "burgundy", "icy tones", "grays", "pure whites"])
                recommended_makeup_colors.extend(["silver eyeshadows", "berry lipsticks", "rosy blushes", "cool-toned highlighters"])
                recommended_jewelry_colors = ["silver", "platinum", "white gold"]
                if "gold" in recommended_jewelry_colors: recommended_jewelry_colors.remove("gold")
                avoid_colors.extend(["yellows", "oranges", "browns with a lot of yellow"])
            elif undertone_classified == "Neutral":
                recommended_clothing_colors.extend(["most colors!", "greens", "blues", "reds", "violets", "grays", "white", "black", "true primary colors"])
                recommended_makeup_colors.extend(["most makeup shades!", "versatile browns", "muted plums"])
                recommended_jewelry_colors = ["gold", "silver", "rose gold"] # Both
                # No specific avoid for neutrals, typically can wear most colors with balanced effect.
            
            # Remove duplicates and display results
            st.markdown(f"**Clothing:** {', '.join(sorted(list(set(recommended_clothing_colors))))}. ")
            if recommended_makeup_colors:
                 st.markdown(f"**Makeup:** {', '.join(sorted(list(set(recommended_makeup_colors))))}. ")
            if recommended_jewelry_colors:
                 st.markdown(f"**Jewelry:** {', '.join(sorted(list(set(recommended_jewelry_colors))))}. ")
            if avoid_colors:
                st.markdown(f"**Colors to possibly avoid:** {', '.join(sorted(list(set(avoid_colors))))}. ")

            st.info("Remember, these are general guidelines. Personal preference and trying things on is always key!")
            
            # Display processed images
            if 'image_with_faces' in analysis_results:
                st.subheader("Processed Image with Detections")
                st.image(analysis_results['image_with_faces'], caption="Face and Skin Region Detected", use_container_width=True) # Changed to use_container_width

            if 'skin_region_crop' in analysis_results:
                st.subheader("Extracted Skin Region")
                st.image(analysis_results['skin_region_crop'], caption="Extracted Forehead Region", width=200)

        else:
            st.error("Image processing failed or no skin tone/undertone could be determined. Please try another image.")

    else:
        st.error("Could not decode the uploaded image. Please ensure it's a valid JPG or PNG.")