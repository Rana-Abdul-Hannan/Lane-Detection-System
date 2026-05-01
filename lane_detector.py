import numpy as np
import os 
import cv2 

class LaneDetector:
    
    def __init__(self, input_folder, output_folder):
        self.input_folder = input_folder
        self.output_folder = output_folder
        print("LaneDetector initialized.")


    def read_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Image not found at {image_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 

    def save_image(self, image, filename_prefix, original_filename):
        if len(image.shape) == 2 or image.shape[2] == 1:
            img_bgr = image  
        else:
            img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        base_name, ext = os.path.splitext(original_filename)
        output_filename = f"{filename_prefix}_{base_name}{ext}"
        output_path = os.path.join(self.output_folder, output_filename)
        
        cv2.imwrite(output_path, img_bgr)
        print(f"     - Saved intermediate result: {output_filename}")
        
    def rgb_to_hsv(self, image_rgb):
        return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV) 


    def get_gaussian_kernel(self, size, sigma=1.0):
        
        kernel = np.zeros((size, size), dtype=np.float64)
        center = size // 2
        s = 2.0 * sigma**2
        
        sum_val = 0
        for i in range(size):
            for j in range(size):
                x = i - center
                y = j - center
                kernel[i, j] = (np.exp(-(x**2 + y**2) / s))
                sum_val += kernel[i, j]
        
        # Normalize the kernel
        return kernel / sum_val

    def custom_convolve(self, image, kernel):
        
        img = image.astype(np.float64)
        img_h, img_w = img.shape
        kernel_h, kernel_w = kernel.shape
        pad_h = kernel_h // 2
        pad_w = kernel_w // 2

        padded_img = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
        output = np.zeros_like(img, dtype=np.float64)

        for i in range(img_h):
            for j in range(img_w):
                roi = padded_img[i:i + kernel_h, j:j + kernel_w]
                
                output[i, j] = np.sum(roi * kernel)
                
        return np.clip(output, 0, 255).astype(np.uint8)

    def custom_gaussian_blur(self, image_channel, kernel_size=5, sigma=1.0):

        kernel = self.get_gaussian_kernel(kernel_size, sigma)
        return self.custom_convolve(image_channel, kernel)


    def hsv_color_filter(self, I_hsv): 
        # MODIFICATION: Returns the combined mask (no B parameter needed)
        
        low_yellow = np.array([20, 100, 100]) 
        high_yellow = np.array([40, 255, 255])
        mask_yellow = cv2.inRange(I_hsv, low_yellow, high_yellow)

        # MODIFICATION: Adjusted white range for better detection
        # Low Saturation (S <= 100) for white/grey, High Value (V >= 180) for brightness
        low_white = np.array([0, 0, 180])  
        high_white = np.array([179, 100, 255]) 
        mask_white = cv2.inRange(I_hsv, low_white, high_white)

        combined_mask = cv2.bitwise_or(mask_white, mask_yellow)
        
        return combined_mask
    
    
    def custom_rgb_to_gray(self, image_rgb):

        if len(image_rgb.shape) < 3: 
            return image_rgb 
            
        R = image_rgb[:, :, 0].astype(np.float64)
        G = image_rgb[:, :, 1].astype(np.float64)
        B = image_rgb[:, :, 2].astype(np.float64)
        
        gray = 0.299 * R + 0.587 * G + 0.114 * B
        
        return np.clip(gray, 0, 255).astype(np.uint8)

    def get_sobel_kernels(self):
        
        Kx = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=np.float64)
        
        Ky = np.array([
            [-1, -2, -1],
            [ 0, 0, 0],
            [ 1, 2, 1]
        ], dtype=np.float64)
        
        return Kx, Ky
    
    
    def custom_non_max_suppression(self, G, Theta):
        
        H, W = G.shape
        NMS = np.copy(G) 
        
        angle = Theta * 180. / np.pi 
        angle[angle < 0] += 180       
        
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                q = 255  
                r = 255           
                
                if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                    q = G[i, j + 1]
                    r = G[i, j - 1]
                elif (22.5 <= angle[i, j] < 67.5):
                    q = G[i - 1, j + 1]
                    r = G[i + 1, j - 1]
                elif (67.5 <= angle[i, j] < 112.5):
                    q = G[i - 1, j]
                    r = G[i + 1, j]
                elif (112.5 <= angle[i, j] < 157.5):
                    q = G[i - 1, j - 1]
                    r = G[i + 1, j + 1]

                if (G[i, j] < r) or (G[i, j] < q):
                    NMS[i, j] = 0  
                
        return NMS.astype(np.uint8) 


    def custom_thresholding_and_hysteresis(self, NMS, low_threshold=50, high_threshold=100):
        
        H, W = NMS.shape
        final_edges = np.zeros((H, W), dtype=np.uint8)
    
        STRONG_EDGE = 255
        WEAK_EDGE = 75  
        NO_EDGE = 0

        strong_i, strong_j = np.where(NMS >= high_threshold)
        weak_i, weak_j = np.where((NMS <= high_threshold) & (NMS >= low_threshold))
        
        final_edges[strong_i, strong_j] = STRONG_EDGE
        final_edges[weak_i, weak_j] = WEAK_EDGE
        
        while True:
        
            strong_r, strong_c = np.where(final_edges == STRONG_EDGE)
            strong_count_before = len(strong_r)
            
            for r, c in zip(strong_r, strong_c):
                for i in range(-1, 2):
                    for j in range(-1, 2):
                        if (i == 0 and j == 0):
                            continue
                        
                        nr, nc = r + i, c + j  
                        
                        if 0 <= nr < H and 0 <= nc < W and final_edges[nr, nc] == WEAK_EDGE:
                            final_edges[nr, nc] = STRONG_EDGE 

            strong_count_after = np.sum(final_edges == STRONG_EDGE)
            
            if strong_count_after == strong_count_before:
                break
                
        final_edges[final_edges == WEAK_EDGE] = NO_EDGE
        
        return final_edges


    def region_of_interest(self, image):
        
        H, W = image.shape
        # MODIFICATION: Wider top coordinates (0.40*W to 0.60*W) to ensure lanes aren't cut off
        vertices = np.array([
            [(int(0.08 * W), H),           
             (int(0.40 * W), int(0.60 * H)), 
             (int(0.60 * W), int(0.60 * H)), 
             (int(0.92 * W), H)]           
        ], dtype=np.int32)
        
        mask = np.zeros_like(image)
        cv2.fillPoly(mask, vertices, 255)
        
        masked_image = cv2.bitwise_and(image, mask)
        
        return masked_image

    def hough_line_transform(self, image):
        
        rho = 1
        theta = np.pi/180
        threshold = 30
        
        lines = cv2.HoughLinesP(image, rho, theta, threshold, np.array([]), 
                                 minLineLength=10, 
                                 maxLineGap=20)
        
        if lines is None:
            return None
            
        return lines.reshape(-1, 4)


    def make_coordinates(self, image, line_parameters):
    
        if line_parameters is None:
            return None
            
        slope, intercept = line_parameters
        
        if np.isnan(slope) or np.isinf(slope) or abs(slope) < 0.001:
            return None
        
        y1 = image.shape[0]  
        y2 = int(y1 * (0.60)) 
        
        try:
            x1 = int((y1 - intercept) / slope)
            x2 = int((y2 - intercept) / slope)
        except Exception:
            return None
        
        return [x1, y1, x2, y2]

    def average_slope_intercept(self, image, lines):
       
        left_fit = []    
        right_fit = []   
        
        if lines is None:
            return None
            
        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)
            
            try:
                parameters = np.polyfit((x1, x2), (y1, y2), 1)
                slope = parameters[0]
                intercept = parameters[1]
            except Exception:
                continue 
            
            if slope < 0: 
                left_fit.append((slope, intercept))
            elif slope > 0: 
                right_fit.append((slope, intercept))
        
        left_fit_average = np.average(left_fit, axis=0) if left_fit else None
        right_fit_average = np.average(right_fit, axis=0) if right_fit else None

        left_line = self.make_coordinates(image, left_fit_average) 
        right_line = self.make_coordinates(image, right_fit_average)
        
        return [left_line, right_line]

    def draw_lines(self, image, lines, color=(255, 0, 0), thickness=10):
    
        line_image = np.zeros_like(image)
        
        if lines is not None:
            for line in lines:
                if line is None:
                    continue
                x1, y1, x2, y2 = line 
                cv2.line(line_image, (x1, y1), (x2, y2), color, thickness)
                
        return line_image


    def process_image(self, image_path):
        original_filename = os.path.basename(image_path)
        print(f"  -> Processing {original_filename}...")

        try:
            # 1. Read Image
            I = self.read_image(image_path) 
            
            # 2. RGB to HSV Conversion
            I_hsv = self.rgb_to_hsv(I)
            H, S, V = cv2.split(I_hsv) 

            # 3. Gaussian Blur (Custom) on V-channel for brightness-based filtering
            V_blurred = self.custom_gaussian_blur(V, kernel_size=5, sigma=1.0)
            
            # 4. Color Thresholding (HSV) - Targets yellow and faint white/grey based on S/V
            combined_hsv_mask = self.hsv_color_filter(I_hsv) 
            
            # 5. Brightness Thresholding (on V-Channel) - Catches all very bright objects (mostly white lanes)
            # Threshold V_blurred (Value/Brightness channel) to catch bright elements
            _, bright_mask = cv2.threshold(V_blurred, 200, 255, cv2.THRESH_BINARY) 
            
            # 6. Final Binary Image (B) - Combine Color and Brightness masks
            # Uses the OR operation to include anything detected as yellow/white/bright
            B = cv2.bitwise_or(combined_hsv_mask, bright_mask)
            
            # 7. Grayscale Conversion (I_gray)
            I_gray = B # The binary mask B is used as the input for Canny
            
            # 8. Canny Step 1: Gradient Calculation
            Kx, Ky = self.get_sobel_kernels()
            
            Gx = self.custom_convolve(I_gray, Kx).astype(np.float64)
            Gy = self.custom_convolve(I_gray, Ky).astype(np.float64)
            
            G = np.sqrt(Gx**2 + Gy**2)
            G_norm = np.clip(G, 0, 255).astype(np.uint8)
            
            Theta = np.arctan2(Gy, Gx) 

            # 9. Canny Step 2: Non-Maximum Suppression
            NMS = self.custom_non_max_suppression(G, Theta)

            # 10. Canny Step 3: Double Thresholding and Hysteresis
            # Using slightly relaxed Canny thresholds to capture fainter edges
            canny_output = self.custom_thresholding_and_hysteresis(NMS, low_threshold=20, high_threshold=80)

            # 11. Region of Interest Masking (WIDER ROI)
            roi_image = self.region_of_interest(canny_output) 

            # 12. Hough Line Transform
            line_segments = self.hough_line_transform(roi_image) 

            # 13. Averaging and Extrapolation (COMMIT 11)
            averaged_lines = self.average_slope_intercept(I, line_segments) 
            
            # 14. Draw Lines and Blend (COMMIT 11)
            line_image = self.draw_lines(I, averaged_lines, color=(255, 0, 0), thickness=15)
            final_output = cv2.addWeighted(I, 0.8, line_image, 1.0, 0)

            # Save intermediate results
            self.save_image(I_hsv, "01_HSV_Output", original_filename) 
            self.save_image(V_blurred, "02_V_Blurred", original_filename) 
            self.save_image(B, "03_Color_Mask", original_filename) # B is now the combined mask
            self.save_image(I_gray, "04_Grayscale", original_filename) 
            self.save_image(G_norm, "05_Gradient_Magnitude", original_filename) 
            self.save_image(NMS, "06_NMS_Output", original_filename) 
            self.save_image(canny_output, "07_Canny_Output", original_filename) 
            self.save_image(roi_image, "08_ROI_Masked", original_filename) 
            
            # Final output save
            self.save_image(final_output, "final_output", original_filename) 
            
        except Exception as e:
            print(f"Error processing {original_filename}: {e}")
            return False

        return True

    def run_pipeline(self):
        image_files = [f for f in os.listdir(self.input_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        image_files.sort() 
        
        if not image_files:
            print(f"Error: No image files found in {self.input_folder}.")
            return

        print(f"Found {len(image_files)} images to process.")
        
        for filename in image_files:
            image_path = os.path.join(self.input_folder, filename)
            self.process_image(image_path)
            
        print("Lane Detection Pipeline executed.")