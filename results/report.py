import os

class LaneReportGenerator:
    def __init__(self, input_folder, output_folder, report_filename="lane_detection_report.html"):
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.report_filename = report_filename
        
        # These must match the prefixes used in LaneDetector.save_image
        self.steps = [
            ("Original", None), 
            ("HSV", "01_HSV_Output"),
            ("V Blurred", "02_V_Blurred"),
            ("Color Mask", "03_Color_Mask"),
            ("Grayscale", "04_Grayscale"),
            ("Gradient", "05_Gradient_Magnitude"),
            ("NMS", "06_NMS_Output"),
            ("Canny", "07_Canny_Output"),
            ("ROI", "08_ROI_Masked"),
            ("Final", "final_output")
        ]

    def generate(self):
        # 1. Get list of original images
        if not os.path.exists(self.input_folder):
            print(f"Error: Input folder '{self.input_folder}' does not exist.")
            return

        image_files = [f for f in os.listdir(self.input_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        image_files.sort()

        if not image_files:
            print("No input images found to generate report.")
            return

        print(f"Generating report for {len(image_files)} processed images...")

        # 2. Start building HTML content
        html_content = self._get_html_header()
        
        # 3. Build the Table Header
        html_content += "<table>\n<thead>\n<tr>\n"
        html_content += "<th>Filename</th>\n" 
        for step_name, _ in self.steps:
            html_content += f"<th>{step_name}</th>\n"
        html_content += "</tr>\n</thead>\n<tbody>\n"

        # 4. Build Table Rows
        for filename in image_files:
            base_name, ext = os.path.splitext(filename)
            
            html_content += "<tr>\n"
            html_content += f"<td class='filename-cell'>{filename}</td>\n"
            
            for step_name, prefix in self.steps:
                
                if prefix is None:
                    img_path = os.path.join(self.input_folder, filename)
                else:
                    output_filename = f"{prefix}_{base_name}{ext}"
                    img_path = os.path.join(self.output_folder, output_filename)
                
                if os.path.exists(img_path):
                    html_content += f"<td><div class='img-container'><img src='{img_path}' alt='{step_name}' loading='lazy'></div></td>\n"
                else:
                    html_content += "<td class='missing'>Not Found</td>\n"
            
            html_content += "</tr>\n"

        # 5. Close HTML
        html_content += "</tbody>\n</table>\n</body>\n</html>"

        # 6. Write to file
        with open(self.report_filename, "w") as f:
            f.write(html_content)
            
        print(f"Report successfully generated: {os.path.abspath(self.report_filename)}")

    def _get_html_header(self):
        return """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Lane Detection Pipeline Report</title>
            <style>
                body {
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    background-color: #1e1e1e;
                    color: #e0e0e0;
                    margin: 0;
                    padding: 20px;
                }
                h1 { text-align: center; color: #4dabf7; }
                table {
                    width: 100%;
                    border-collapse: collapse;
                    display: block;
                    overflow-x: auto;
                    white-space: nowrap;
                }
                thead {
                    background-color: #333;
                    position: sticky;
                    top: 0;
                    z-index: 10;
                }
                th {
                    padding: 15px;
                    text-align: center;
                    border-bottom: 2px solid #4dabf7;
                    min-width: 200px;
                    font-size: 1.1em;
                }
                td {
                    padding: 10px;
                    border-bottom: 1px solid #444;
                    text-align: center;
                    vertical-align: middle;
                }
                tr:hover { background-color: #2c2c2c; }
                
                .filename-cell {
                    font-weight: bold;
                    color: #4dabf7;
                    position: sticky;
                    left: 0;
                    background-color: #1e1e1e; /* Matches body bg to cover scrolling items */
                    z-index: 5;
                    border-right: 2px solid #444;
                }
                tr:hover .filename-cell { background-color: #2c2c2c; }

                img {
                    width: 200px;
                    height: auto;
                    border-radius: 4px;
                    transition: transform 0.2s;
                    border: 1px solid #555;
                }
                img:hover {
                    transform: scale(1.5);
                    z-index: 100;
                    position: relative;
                    border-color: #4dabf7;
                    box-shadow: 0 0 15px rgba(0,0,0,0.5);
                }
                .missing { color: #ff6b6b; font-style: italic; }
            </style>
        </head>
        <body>
            <h1>Lane Detection Pipeline Results</h1>
        """

if __name__ == "__main__":
    # --- CONFIGURATION ---
    # Ensure these match the folders used in your main script
    INPUT_DIR = "./images"
    OUTPUT_DIR = "lane-detection-Rana-Abdul-Hannan\results"
    
    generator = LaneReportGenerator(INPUT_DIR, OUTPUT_DIR)
    generator.generate()