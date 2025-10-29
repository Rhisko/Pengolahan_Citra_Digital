import cv2  
import matplotlib.pyplot as plt  
import numpy as np  

# Function to load an image from file
def load_image(image_path):
    return cv2.imread(image_path)  # Read the image using OpenCV in BGR color format

# Function to convert a color image to grayscale
def convert_to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert BGR to Grayscale (1 channel image)

# Function to reduce noise using Gaussian Blur
def reduce_noise(gray):
    return cv2.GaussianBlur(gray, (5, 5), 0)  # Apply Gaussian Blur with 5x5 kernel to smooth the image

# Function to enhance contrast using histogram equalization
def enhance_contrast(gray, apply_equalization=False):
    if apply_equalization:
        return cv2.equalizeHist(gray)  # Improve contrast if enabled
    return gray  # Return the original image if not enhancing contrast

# Function to segment the image using thresholding (Otsu method)
def segment_image(gray_blur):
    # Automatically find the best threshold value using Otsu's method
    _, thresh = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh  # Return the binary (black & white) image

# Function to apply morphological transformation to clean the binary image
def apply_morphology(thresh):
    kernel = np.ones((3, 3), np.uint8)  # Create a 3x3 square kernel
    return cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)  # Apply closing to fill small holes in objects

# Function to detect and count objects in the image
def detect_and_count_objects(morphed_image, original_image):
    # Find all external contours in the binary image
    contours, _ = cv2.findContours(morphed_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output_image = original_image.copy()  # Make a copy of the original image to draw rectangles
    count = 0  # Start with 0 detected objects

    for cnt in contours:
        area = cv2.contourArea(cnt)  # Calculate the area of each contour
        if area > 500:  # Only consider contours with area larger than 500 pixels
            x, y, w, h = cv2.boundingRect(cnt)  # Get the bounding rectangle (x, y, width, height)
            cv2.rectangle(output_image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw a green box
            count += 1  # Increase the object count

    return output_image, count  # Return the image with boxes and the total count

# Function to show the image using matplotlib
def show_image(title, image, cmap_type=None):
    plt.figure()  # Create a new figure
    if cmap_type:
        plt.imshow(image, cmap=cmap_type)  # Show grayscale image
    else:
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))  # Convert BGR to RGB for correct color
    plt.title(title)  # Set the title of the image
    plt.axis('off')  # Hide the axes for better view
    plt.show()  # Display the image

# Main function to run the whole process
def main():
    # Path to the input image
    image_path = 'kemacetan.jpg'  # Replace with your image file path

    # Step a: Load the image
    image = load_image(image_path)
    show_image("Original Image", image)

    # Step b1: Convert the image to grayscale
    gray = convert_to_grayscale(image)
    show_image("Grayscale Image", gray, cmap_type='gray')

    # Step b2: Apply Gaussian blur to remove noise
    blurred = reduce_noise(gray)
    show_image("Gaussian Blur", blurred, cmap_type='gray')

    # Step b3: Enhance contrast (optional - enabled here)
    equalized = enhance_contrast(blurred, apply_equalization=True)
    show_image("Contrast Enhanced (Equalized Histogram)", equalized, cmap_type='gray')

    # Step c: Segment the image using Otsu Thresholding
    thresh = segment_image(equalized)
    show_image("Thresholded Image", thresh, cmap_type='gray')

    # Step d: Apply morphological closing to clean the image
    morphed = apply_morphology(thresh)
    show_image("Morphological Transformation", morphed, cmap_type='gray')

    # Step e: Detect and count objects (cars)
    result, count = detect_and_count_objects(morphed, image)
    show_image(f"Detected Objects: {count}", result)

# Run the main function if this script is executed
if __name__ == "__main__":
    main()
