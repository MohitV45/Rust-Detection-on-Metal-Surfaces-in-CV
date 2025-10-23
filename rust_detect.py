import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from datetime import datetime

# --- CONFIGURATION SECTION ---
IMG_PATH = "images/"
LOG_FILE = "rust_analysis_log.csv"

# Color to cover the rust with (BGR format)
RUST_COVER_COLOR = (0, 0, 0)  # Black

# L*a*b* range for rust (tuned for reddish-brown)
LAB_MIN = np.array([20, 135, 130])
LAB_MAX = np.array([200, 255, 255]) 

# Contour Filtering Parameters
MIN_RUST_AREA_PIXELS = 800  
MIN_RUST_SOLIDITY = 0.5    

# Severity Thresholds (Based on Rust Percentage)
SEVERITY_THRESHOLDS = [
    (15.0, "Critical 🔴"),
    (5.0, "Moderate 🟠"),
    (0.0, "Minor 🟢")
]
# --- END CONFIGURATION SECTION ---

def get_severity_category(percent):
    """Assigns a category based on the rust percentage."""
    for threshold, category in SEVERITY_THRESHOLDS:
        if percent >= threshold:
            return category
    return "None ⚪"

def initialize_log():
    """Creates the CSV log file if it doesn't exist."""
    if not os.path.exists(LOG_FILE):
        df = pd.DataFrame(columns=[
            'Timestamp', 'Image_File', 'Rust_Coverage_Percent', 
            'Avg_Darkness_Proxy_0_255', 'Significant_Patch_Count', 
            'Severity_Category'
        ])
        df.to_csv(LOG_FILE, index=False)
    
def log_results(data):
    """Appends a new row of analysis data to the CSV log."""
    df = pd.DataFrame([data])
    df.to_csv(LOG_FILE, mode='a', header=False, index=False)

# Initialize the log file
initialize_log()
print(f"Starting analysis. Results logged to {LOG_FILE}.")

# Main processing loop
for file in os.listdir(IMG_PATH):
    if not (file.lower().endswith((".jpg", ".png", ".jpeg"))):
        continue

    path = os.path.join(IMG_PATH, file)
    img = cv2.imread(path)
    if img is None:
        print(f"⚠️ Skipping {file} (could not read)")
        continue

    img = cv2.resize(img, (800, 600))
    height, width, _ = img.shape
    total_area = height * width

    # --- DETECTION AND MASK GENERATION (L*a*b*) ---
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    mask = cv2.inRange(lab, LAB_MIN, LAB_MAX)

    # Morphological clean-up
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # --- METRICS CALCULATION (Filtered Contours) ---
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rust_area = 0
    total_value_sum = 0
    significant_patch_count = 0
    
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_RUST_AREA_PIXELS: continue
        
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area > 0 else 0
        
        if solidity < MIN_RUST_SOLIDITY: continue
            
        significant_patch_count += 1
        rust_area += area
        
        # Calculate darkness proxy (V-channel)
        contour_mask = np.zeros_like(mask, dtype=np.uint8)
        cv2.drawContours(contour_mask, [c], -1, 255, -1)
        v_channel = hsv[:, :, 2]
        rust_value_pixels = v_channel[contour_mask == 255]
        if rust_value_pixels.size > 0:
            total_value_sum += np.sum(rust_value_pixels)
    
    rust_percent = (rust_area / total_area) * 100
    avg_rust_value_proxy = (255 - (total_value_sum / rust_area)) if rust_area > 0 else 0
    severity_category = get_severity_category(rust_percent)

    # --- IMAGE GENERATION FOR PLOTTING ---
    
    # Image 2: Original Image with Rust Blacked Out (Your isolated image)
    img_rust_blacked_out = img.copy()
    img_rust_blacked_out[mask == 255] = RUST_COVER_COLOR
    
    # --- LOGGING ---
    log_data = {
        'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'Image_File': file,
        'Rust_Coverage_Percent': f"{rust_percent:.2f}",
        'Avg_Darkness_Proxy_0_255': f"{avg_rust_value_proxy:.1f}",
        'Significant_Patch_Count': significant_patch_count,
        'Severity_Category': severity_category
    }
    log_results(log_data)
    
    # --- VISUALIZATION (2 PLOTS ONLY) ---
    print(f"✅ {file} → Coverage: {rust_percent:.2f}% | Severity: {severity_category}")

    plt.figure(figsize=(12, 6)) # Adjusted figure size for 2 plots

    # Plot 1: Original Image (Normal)
    plt.subplot(1, 2, 1) # 1 row, 2 columns, 1st plot
    plt.title(f"Original: {file}")
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    # Plot 2: Original Image with Rust Blacked Out (Isolated)
    plt.subplot(1, 2, 2) # 1 row, 2 columns, 2nd plot
    title_text_blacked = (
        f"Rust Blacked Out ({severity_category})\n"
        f"Coverage: {rust_percent:.2f}% | Patches: {significant_patch_count}"
    )
    plt.title(title_text_blacked, color='black') 
    plt.imshow(cv2.cvtColor(img_rust_blacked_out, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

print("\nAnalysis complete. Two images displayed: Original and Rust Blacked Out.")