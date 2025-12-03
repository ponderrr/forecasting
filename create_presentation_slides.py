"""
Generate PowerPoint slides for M5 Forecasting presentation
Matches existing dark theme style
"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pathlib import Path
import json

# Paths
PROJECT_DIR = Path('C:/Users/mrfro/forecasting')
RESULTS_DIR = PROJECT_DIR / 'outputs' / 'rebuild_overnight'
OUTPUT_DIR = PROJECT_DIR / 'presentation'
OUTPUT_DIR.mkdir(exist_ok=True)

# Colors (matching existing dark theme)
DARK_BG = RGBColor(30, 30, 30)
WHITE = RGBColor(255, 255, 255)
LIGHT_GRAY = RGBColor(180, 180, 180)
ACCENT_GREEN = RGBColor(46, 204, 113)
ACCENT_BLUE = RGBColor(52, 152, 219)
ACCENT_ORANGE = RGBColor(230, 126, 34)
ACCENT_RED = RGBColor(231, 76, 60)


def create_slide(prs, title, content_bullets, highlight_text=None):
    """Create a standard content slide"""
    slide_layout = prs.slide_layouts[6]  # Blank
    slide = prs.slides.add_slide(slide_layout)
    
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    title_frame = title_box.text_frame
    title_para = title_frame.paragraphs[0]
    title_para.text = title
    title_para.font.size = Pt(32)
    title_para.font.bold = True
    title_para.font.color.rgb = WHITE
    
    # Content bullets
    content_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(9), Inches(5.5))
    content_frame = content_box.text_frame
    content_frame.word_wrap = True
    
    for i, bullet in enumerate(content_bullets):
        if i == 0:
            para = content_frame.paragraphs[0]
        else:
            para = content_frame.add_paragraph()
        
        para.text = bullet
        para.font.size = Pt(18)
        para.font.color.rgb = LIGHT_GRAY
        para.space_after = Pt(8)
    
    # Optional highlight box
    if highlight_text:
        highlight_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.2), Inches(9), Inches(0.5))
        highlight_frame = highlight_box.text_frame
        highlight_para = highlight_frame.paragraphs[0]
        highlight_para.text = highlight_text
        highlight_para.font.size = Pt(14)
        highlight_para.font.bold = True
        highlight_para.font.color.rgb = ACCENT_GREEN
    
    return slide


def create_two_column_slide(prs, title, left_title, left_bullets, right_title, right_bullets):
    """Create a two-column comparison slide"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    title_frame = title_box.text_frame
    title_para = title_frame.paragraphs[0]
    title_para.text = title
    title_para.font.size = Pt(32)
    title_para.font.bold = True
    title_para.font.color.rgb = WHITE
    
    # Left column header
    left_header = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(4), Inches(0.5))
    left_header.text_frame.paragraphs[0].text = left_title
    left_header.text_frame.paragraphs[0].font.size = Pt(20)
    left_header.text_frame.paragraphs[0].font.bold = True
    left_header.text_frame.paragraphs[0].font.color.rgb = ACCENT_RED
    
    # Left column content
    left_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.8), Inches(4), Inches(4.5))
    left_frame = left_box.text_frame
    left_frame.word_wrap = True
    for i, bullet in enumerate(left_bullets):
        para = left_frame.paragraphs[0] if i == 0 else left_frame.add_paragraph()
        para.text = f"• {bullet}"
        para.font.size = Pt(16)
        para.font.color.rgb = LIGHT_GRAY
        para.space_after = Pt(6)
    
    # Right column header
    right_header = slide.shapes.add_textbox(Inches(5.2), Inches(1.2), Inches(4), Inches(0.5))
    right_header.text_frame.paragraphs[0].text = right_title
    right_header.text_frame.paragraphs[0].font.size = Pt(20)
    right_header.text_frame.paragraphs[0].font.bold = True
    right_header.text_frame.paragraphs[0].font.color.rgb = ACCENT_GREEN
    
    # Right column content
    right_box = slide.shapes.add_textbox(Inches(5.2), Inches(1.8), Inches(4), Inches(4.5))
    right_frame = right_box.text_frame
    right_frame.word_wrap = True
    for i, bullet in enumerate(right_bullets):
        para = right_frame.paragraphs[0] if i == 0 else right_frame.add_paragraph()
        para.text = f"• {bullet}"
        para.font.size = Pt(16)
        para.font.color.rgb = LIGHT_GRAY
        para.space_after = Pt(6)
    
    return slide


def create_metrics_slide(prs, title, metrics_dict):
    """Create a metrics display slide"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    title_frame = title_box.text_frame
    title_para = title_frame.paragraphs[0]
    title_para.text = title
    title_para.font.size = Pt(32)
    title_para.font.bold = True
    title_para.font.color.rgb = WHITE
    
    # Metrics in two columns
    y_pos = 1.3
    col = 0
    for i, (metric, value) in enumerate(metrics_dict.items()):
        x = 0.5 + (col * 5)
        
        # Metric name
        name_box = slide.shapes.add_textbox(Inches(x), Inches(y_pos), Inches(4), Inches(0.4))
        name_box.text_frame.paragraphs[0].text = metric
        name_box.text_frame.paragraphs[0].font.size = Pt(18)
        name_box.text_frame.paragraphs[0].font.color.rgb = LIGHT_GRAY
        
        # Metric value
        value_box = slide.shapes.add_textbox(Inches(x), Inches(y_pos + 0.35), Inches(4), Inches(0.5))
        value_box.text_frame.paragraphs[0].text = str(value)
        value_box.text_frame.paragraphs[0].font.size = Pt(28)
        value_box.text_frame.paragraphs[0].font.bold = True
        value_box.text_frame.paragraphs[0].font.color.rgb = ACCENT_GREEN
        
        col += 1
        if col > 1:
            col = 0
            y_pos += 1.2
    
    return slide


def add_image_slide(prs, title, image_path, caption=""):
    """Add slide with image"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(9), Inches(0.6))
    title_frame = title_box.text_frame
    title_para = title_frame.paragraphs[0]
    title_para.text = title
    title_para.font.size = Pt(28)
    title_para.font.bold = True
    title_para.font.color.rgb = WHITE
    
    # Image
    if Path(image_path).exists():
        slide.shapes.add_picture(str(image_path), Inches(0.3), Inches(0.9), width=Inches(9.4))
    
    # Caption
    if caption:
        cap_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.8), Inches(9), Inches(0.4))
        cap_box.text_frame.paragraphs[0].text = caption
        cap_box.text_frame.paragraphs[0].font.size = Pt(12)
        cap_box.text_frame.paragraphs[0].font.color.rgb = LIGHT_GRAY
        cap_box.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    
    return slide


def create_full_presentation():
    """Create the complete presentation"""
    print("Creating PowerPoint presentation...")
    
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)
    
    # Load metrics
    metrics_path = RESULTS_DIR / 'aggregate_metrics.json'
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
    else:
        metrics = {
            'r2': 0.8204,
            'rmse': 42.21,
            'mae': 25.58,
            'directional_accuracy': 38.68
        }
    
    slides_dir = RESULTS_DIR / 'slides'
    
    # ========================================
    # SLIDE 1: Title
    # ========================================
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(2.5), Inches(9), Inches(1.5))
    title_box.text_frame.paragraphs[0].text = "Time Series Forecasting System"
    title_box.text_frame.paragraphs[0].font.size = Pt(44)
    title_box.text_frame.paragraphs[0].font.bold = True
    title_box.text_frame.paragraphs[0].font.color.rgb = WHITE
    title_box.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    
    sub_box = slide.shapes.add_textbox(Inches(0.5), Inches(4), Inches(9), Inches(1))
    sub_box.text_frame.paragraphs[0].text = "CMPS 441 - Senior Project\nAndrew | Southeastern Louisiana University"
    sub_box.text_frame.paragraphs[0].font.size = Pt(24)
    sub_box.text_frame.paragraphs[0].font.color.rgb = LIGHT_GRAY
    sub_box.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    
    # ========================================
    # SLIDE 2: Dataset
    # ========================================
    create_slide(prs, "Dataset: M5 Walmart Forecasting (Kaggle)", [
        "• CSV Files: sales_train_validation.csv, calendar.csv, sell_prices.csv",
        "• Data Size: 30,490 products, 1,941 days (~5.3 years), 10 stores",
        "• Categories: FOODS, HOBBIES, HOUSEHOLD across CA, TX, WI",
        "• Sampled: 500 products (50 per store) for computational feasibility",
        "• Weekly Aggregation: Converted daily → weekly to reduce noise",
        "• Challenge: Intermittent demand (many zero-sale periods)"
    ])
    
    # ========================================
    # SLIDE 3: Data Split (NEW - shows proper methodology)
    # ========================================
    create_two_column_slide(prs, 
        "Proper Time Series Validation",
        "❌ Initial Approach (Problematic)",
        [
            "97% train / 3% validation",
            "260 weeks train, 8 weeks val",
            "Features computed before split",
            "Validation data leaked into features",
            "Resulted in inflated metrics"
        ],
        "✅ Corrected Approach",
        [
            "80% train / 20% validation",
            "214 weeks train, 60 weeks val",
            "Split FIRST, then compute features",
            "No data leakage",
            "Honest, trustworthy metrics"
        ]
    )
    
    # ========================================
    # SLIDE 4: Train/Val Split Visualization
    # ========================================
    split_img = slides_dir / 'slide_1_train_val_split.png'
    if split_img.exists():
        add_image_slide(prs, "80/20 Time Series Split", split_img,
                       "214 weeks training (80%) | 60 weeks validation (20%)")
    
    # ========================================
    # SLIDE 5: Feature Engineering
    # ========================================
    create_slide(prs, "Feature Engineering (34 Features)", [
        "• Lag Features: 1, 2, 3, 4, 8, 12, 26, 52 weeks back",
        "• Rolling Statistics: Mean, std, min, max (4, 8, 13, 26, 52 week windows)",
        "• Seasonal: Week of year, same week last year, quarter",
        "• Product-Level: Mean sales, standard deviation, max sales",
        "• Time Indicators: Week number, month, year",
        "• Critical: Features computed AFTER train/val split to prevent leakage"
    ], 
    highlight_text="All features use only historically available information")
    
    # ========================================
    # SLIDE 6: Feature Importance
    # ========================================
    importance_img = slides_dir / 'slide_3_feature_importance.png'
    if importance_img.exists():
        add_image_slide(prs, "Top Features by Importance", importance_img,
                       "lag_1w (last week's sales) is most predictive, followed by seasonality")
    
    # ========================================
    # SLIDE 7: Model Architecture (Simplified)
    # ========================================
    create_slide(prs, "Model Architecture", [
        "• Algorithm: LightGBM (Light Gradient Boosting Machine)",
        "• Why LightGBM: Fast, handles tabular data well, built-in feature importance",
        "• Optimization: Bayesian search with Optuna (100 trials)",
        "• GPU Acceleration: NVIDIA RTX 5060 Ti (16GB VRAM)",
        "• Key Parameters:",
        "  - num_leaves: 73 | max_depth: 9",
        "  - learning_rate: 0.0378 | n_estimators: 1,949",
        "• Training Time: ~4 minutes (GPU-accelerated)"
    ])
    
    # ========================================
    # SLIDE 8: Architecture Diagram
    # ========================================
    arch_img = slides_dir / 'slide_2_architecture.png'
    if arch_img.exists():
        add_image_slide(prs, "Pipeline Architecture", arch_img,
                       "Clean, reproducible ML pipeline with proper validation")
    
    # ========================================
    # SLIDE 9: Results
    # ========================================
    create_metrics_slide(prs, "Model Performance (Honest Metrics)", {
        "R² Score": "0.8204 (82% variance explained)",
        "RMSE": "42.21 units",
        "MAE": "25.58 units",
        "SMAPE": "45.24%",
        "Directional Accuracy": "38.68%",
        "Products Evaluated": "500"
    })
    
    # ========================================
    # SLIDE 10: Metrics Distribution
    # ========================================
    dist_img = slides_dir / 'slide_4_metrics_distribution.png'
    if dist_img.exists():
        add_image_slide(prs, "Metrics Distribution Across Products", dist_img,
                       "Performance varies by product - some easier to predict than others")
    
    # ========================================
    # SLIDE 11: Sample Predictions
    # ========================================
    pred_img = slides_dir / 'slide_5_predictions_sample.png'
    if pred_img.exists():
        add_image_slide(prs, "Sample Predictions vs Actuals", pred_img,
                       "12 randomly selected products showing prediction quality")
    
    # ========================================
    # SLIDE 12: Interpreting Results
    # ========================================
    create_slide(prs, "Interpreting the Results", [
        "• R² = 0.82: Model explains 82% of sales variance - STRONG result",
        "• Directional Accuracy = 38.68%: Challenging for intermittent demand",
        "  - M5 has many products with sporadic sales (0, 0, 3, 0, 1, 0, 2...)",
        "  - Predicting up/down on near-zero values is inherently noisy",
        "• RMSE = 42.21: Higher than inflated metrics, but HONEST",
        "• Key Insight: Magnitude prediction (R²) is strong;",
        "  direction prediction is harder due to data characteristics"
    ],
    highlight_text="These metrics are trustworthy - no data leakage")
    
    # ========================================
    # SLIDE 13: Lessons Learned (NEW - Critical Slide)
    # ========================================
    create_slide(prs, "Lessons Learned: Validation Methodology", [
        "• Initial Attempt: Achieved 94.69% directional accuracy",
        "  - Seemed impressive, but forecasts collapsed when deployed",
        "  - Discovered DATA LEAKAGE in feature engineering",
        "",
        "• The Problem: Features computed on FULL dataset before split",
        "  - Validation rows contained information about their own values",
        "  - Model learned to 'copy the answer' instead of real patterns",
        "",
        "• The Fix: Proper time series cross-validation",
        "  - Split data FIRST (80/20), then compute features",
        "  - Ensures validation simulates real forecasting conditions",
        "",
        "• Key Takeaway: If metrics look too good, investigate!"
    ])
    
    # ========================================
    # SLIDE 14: Technical Achievements
    # ========================================
    create_slide(prs, "Technical Achievements", [
        "✓ Built end-to-end ML pipeline for time series forecasting",
        "✓ Processed 30K+ products with memory-efficient techniques",
        "✓ Engineered 34 features from domain knowledge",
        "✓ Implemented Bayesian hyperparameter optimization (Optuna)",
        "✓ Leveraged GPU acceleration (RTX 5060 Ti)",
        "✓ Identified and fixed data leakage - critical ML skill",
        "✓ Achieved 82% variance explained (R²) on held-out data"
    ])
    
    # ========================================
    # SLIDE 15: Future Work
    # ========================================
    create_slide(prs, "Future Work", [
        "• Hierarchical Forecasting: Aggregate predictions across stores/categories",
        "• External Features: Weather, holidays, promotions",
        "• Deep Learning: LSTM or Transformer models for sequence patterns",
        "• Probabilistic Forecasting: Prediction intervals, uncertainty quantification",
        "• Real-time Pipeline: Streaming data, automated retraining",
        "• A/B Testing: Compare against baseline models in production"
    ])
    
    # ========================================
    # SLIDE 16: Thank You
    # ========================================
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(2.5), Inches(9), Inches(1.5))
    title_box.text_frame.paragraphs[0].text = "Thank You!"
    title_box.text_frame.paragraphs[0].font.size = Pt(44)
    title_box.text_frame.paragraphs[0].font.bold = True
    title_box.text_frame.paragraphs[0].font.color.rgb = WHITE
    title_box.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    
    sub_box = slide.shapes.add_textbox(Inches(0.5), Inches(4), Inches(9), Inches(1))
    sub_box.text_frame.paragraphs[0].text = "Questions?\n\nAndrew | CMPS 441 | Fall 2025"
    sub_box.text_frame.paragraphs[0].font.size = Pt(24)
    sub_box.text_frame.paragraphs[0].font.color.rgb = LIGHT_GRAY
    sub_box.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    
    # Save
    output_path = OUTPUT_DIR / 'M5_Forecasting_Final.pptx'
    prs.save(output_path)
    print(f"\n✅ Presentation saved to: {output_path}")
    print(f"   Total slides: {len(prs.slides)}")
    
    return output_path


if __name__ == "__main__":
    # Install python-pptx if needed
    try:
        from pptx import Presentation
    except ImportError:
        import subprocess
        subprocess.run(['pip', 'install', 'python-pptx'])
        from pptx import Presentation
    
    create_full_presentation()

