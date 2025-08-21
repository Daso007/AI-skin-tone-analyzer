# Import necessary libraries
import cv2        # OpenCV library for image processing
import matplotlib.pyplot as plt # For displaying images easily
import numpy as np # For numerical operations, especially with image data
import os         # For operating system related functionalities, like path handling

# --- Configuration ---
IMAGE_PATH = 'person_face.jpg'
FACE_CASCADE_PATH = 'haarcascade_frontalface_default.xml'
OUTPUT_IMAGE_PATH = 'face_detected_output.jpg' # Output for debugging purposes

# Define constants for the forehead region percentage within the detected face
# These are approximate percentages; you can fine-tune them
FOREHEAD_TOP_OFFSET_PERCENT = 0.05       # Start 5% down from top of face (moved up slightly)
FOREHEAD_HEIGHT_PERCENT = 0.15           # Take 15% of the face height for forehead (made slightly shorter)
FOREHEAD_WIDTH_REDUCTION_PERCENT = 0.20 # Reduce width by 20% on each side to avoid hair

# --- Main Script ---

# 1. Load the image
image = cv2.imread(IMAGE_PATH)

# 2. Check if the image was loaded successfully
if image is None:
    print(f"Error: Could not load image from {IMAGE_PATH}")
    print("Please check if the image path is correct and the file exists.")
else:
    print(f"Image '{IMAGE_PATH}' loaded successfully!")
    print(f"Image dimensions (height, width, channels): {image.shape}")

    # 3. Convert image to grayscale for face detection
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 4. Load the pre-trained face detection model
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

    if face_cascade.empty():
        print(f"Error: Could not load face cascade from {FACE_CASCADE_PATH}")
        print("Please ensure the 'haarcascade_frontalface_default.xml' file is in your project folder.")
    else:
        print("Face cascade classifier loaded successfully.")

        # 5. Perform Face Detection
        # detectMultiScale searches for objects of different sizes in the input image.
        faces = face_cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

        if len(faces) == 0:
            print("No faces detected in the image.")
        else:
            print(f"Detected {len(faces)} face(s).")

            # Create a copy of the original image to draw on
            image_with_faces = image.copy()

            # Process only the first detected face for simplicity
            (x, y, w, h) = faces[0]

            print(f"DEBUG: Detected Face ROI - x={x}, y={y}, width={w}, height={h}")

            # Draw a thick blue rectangle around the detected face on the copy
            cv2.rectangle(image_with_faces, (x, y), (x+w, y+h), (255, 0, 0), 10) # BGR (Blue), 10px thickness

            # --- Step 4: Extracting Skin Region (e.g., Forehead) ---

            # 4.1. Crop the entire detected face region
            # Slicing images works as: image[y_start:y_end, x_start:x_end]
            face_crop = image[y : y+h, x : x+w]
            print(f"DEBUG: Face crop dimensions: {face_crop.shape}")

            # 4.2. Define and extract forehead region within the cropped face
            fh_x1 = int(w * FOREHEAD_WIDTH_REDUCTION_PERCENT) # Start inward from left
            fh_y1 = int(h * FOREHEAD_TOP_OFFSET_PERCENT)       # Start a bit down from the top
            fh_x2 = int(w * (1 - FOREHEAD_WIDTH_REDUCTION_PERCENT)) # End inward from right
            fh_y2 = int(h * (FOREHEAD_TOP_OFFSET_PERCENT + FOREHEAD_HEIGHT_PERCENT)) # End based on height

            # Ensure coordinates are within bounds of the face_crop
            fh_x1 = max(0, fh_x1)
            fh_y1 = max(0, fh_y1)
            fh_x2 = min(w, fh_x2)
            fh_y2 = min(h, fh_y2)

            skin_region = None # Initialize skin_region

            # Check if calculated dimensions are valid (width and height > 0)
            if fh_x2 <= fh_x1 or fh_y2 <= fh_y1 or (fh_y2 - fh_y1) == 0 or (fh_x2 - fh_x1) == 0:
                print("Warning: Forehead region calculation resulted in invalid or zero dimensions. Adjust FOREHEAD_ constants.")
            else:
                skin_region = face_crop[fh_y1 : fh_y2, fh_x1 : fh_x2]
                print(f"DEBUG: Skin region (forehead) dimensions: {skin_region.shape}")

                # Optional: Draw a green rectangle on the main image to visualize the extracted skin region
                # Translate forehead coordinates back to original image coordinates
                orig_x1_skin = x + fh_x1
                orig_y1_skin = y + fh_y1
                orig_x2_skin = x + fh_x2
                orig_y2_skin = y + fh_y2
                cv2.rectangle(image_with_faces,
                              (orig_x1_skin, orig_y1_skin),
                              (orig_x2_skin, orig_y2_skin),
                              (0, 255, 0), 5) # Green rectangle, 5px thickness

            # --- Step 5: Analyzing Skin Color ---
            if skin_region is not None and skin_region.size > 0: # Check if skin_region was successfully extracted and is not empty
                # Calculate the average color in BGR (Blue, Green, Red)
                average_bgr = np.mean(skin_region, axis=(0, 1))
                average_b = int(round(average_bgr[0]))
                average_g = int(round(average_bgr[1]))
                average_r = int(round(average_bgr[2]))

                print(f"\nAverage Skin Color (BGR): ({average_b}, {average_g}, {average_r})")
                print(f"Average Skin Color (RGB): ({average_r}, {average_g}, {average_b})")

                # Convert the average BGR to HSV for more robust classification
                average_bgr_pixel = np.array([[[average_b, average_g, average_r]]], dtype=np.uint8)
                average_hsv_pixel = cv2.cvtColor(average_bgr_pixel, cv2.COLOR_BGR2HSV)
                average_h = int(round(average_hsv_pixel[0,0,0]))
                average_s = int(round(average_hsv_pixel[0,0,1]))
                average_v = int(round(average_hsv_pixel[0,0,2]))

                print(f"Average Skin Color (HSV): ({average_h}, {average_s}, {average_v})\n")

                # Optional: Create a solid color block image with the detected average color for visual verification
                color_block = np.zeros((100, 100, 3), dtype=np.uint8)
                color_block[:, :] = (average_b, average_g, average_r)
                color_block_rgb = cv2.cvtColor(color_block, cv2.COLOR_BGR2RGB)

                plt.figure(figsize=(2, 2))
                plt.imshow(color_block_rgb)
                plt.title("Detected Skin Color")
                plt.axis('off')
                plt.show()
                print("Solid color block for detected skin tone displayed. Close to continue.")

                # --- Step 6: Basic Skin Tone Classification ---
                skin_tone = "Undetermined" # Default classification

                # Using Hue and Value (Brightness) for basic classification
                # Hue in OpenCV is 0-179. Skin tones typically fall within a range of 0-20.
                if 0 <= average_h <= 20 or average_h >= 160: # Broad range for skin tones
                    if average_v > 190:
                        skin_tone = "Very Light"
                    elif average_v > 140:
                        skin_tone = "Light"
                    elif average_v > 90:
                        skin_tone = "Medium"
                    else: # average_v <= 90
                        skin_tone = "Dark"
                else:
                    skin_tone = "Non-Skin/Unusual Tone (Hue out of typical range)"

                print(f"--- Skin Tone Classification ---")
                print(f"Predicted Skin Tone: {skin_tone}")
                print(f"---")

                if skin_tone == "Very Light":
                    print("Recommended Colors: Soft pastels, light blues, cool greens, gentle pinks, ivory, silver, light grays. Avoid harsh blacks and oranges.")
                    print("Examples: Powder blue, mint green, lavender, rose pink, cream.")
                elif skin_tone == "Light":
                    print("Recommended Colors: Cool tones like blues, greens, purples. Jewel tones, deep reds, navy, emerald green, royal blue, charcoal gray.")
                    print("Examples: Navy, teal, burgundy, sapphire, dark emerald.")
                elif skin_tone == "Medium":
                    print("Recommended Colors: Earth tones, warmer colors like olive green, rich browns, gold, warm reds, mustard yellow. Also suitable are peach, coral, turquoise.")
                    print("Examples: Olive green, terracotta, copper, golden yellow, chocolate brown.")
                elif skin_tone == "Dark":
                    print("Recommended Colors: Rich and vibrant colors that provide contrast like bright whites, jewel tones, deep purples, fuchsia, gold, intense blues, emerald greens.")
                    print("Examples: Electric blue, pure white, bright magenta, ruby red, forest green.")
                else: # "Non-Skin/Unusual Tone" or "Undetermined"
                    print("Could not confidently determine skin tone for precise color recommendations. Please ensure the image is a clear close-up of the face under good lighting.")
            
                print("--------------------------------------\n")

            # --- Display images (all parts together) ---

            # Display the original image with both face and forehead rectangles
            image_rgb_with_rects = cv2.cvtColor(image_with_faces, cv2.COLOR_BGR2RGB)
            plt.figure(figsize=(8, 6)) # Create a new figure
            plt.imshow(image_rgb_with_rects)
            plt.title("Face and Skin Region Detected!")
            plt.axis('off')
            plt.show()
            print("Image with face and skin region displayed. Close the window.")

            # Display the cropped forehead region alone for verification
            if skin_region is not None and skin_region.shape[0] > 0 and skin_region.shape[1] > 0:
                skin_region_rgb = cv2.cvtColor(skin_region, cv2.COLOR_BGR2RGB)
                plt.figure(figsize=(4, 4)) # Smaller figure for the crop
                plt.imshow(skin_region_rgb)
                plt.title("Extracted Skin Region (Forehead)")
                plt.axis('off')
                plt.show()
                print("Extracted skin region displayed. Close the window.")
            else:
                print("Could not display extracted skin region because it was invalid or empty.")


            print("All image windows displayed. Close them to exit the script.")

            # Still save the output image for external verification
            try:
                cv2.imwrite(OUTPUT_IMAGE_PATH, image_with_faces)
                print(f"Image with rectangles saved to: {OUTPUT_IMAGE_PATH}")
            except Exception as e:
                print(f"Error saving image: {e}")