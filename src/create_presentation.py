"""
M5 Forecasting System - PowerPoint Presentation Creator
========================================================

Creates a professional PowerPoint presentation for the M5 Forecasting
Senior Project showcasing results and methodology.

Author: Andrew
Date: November 2025
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pathlib import Path
import pandas as pd

# Paths
PROJECT_DIR = Path('C:/Users/mrfro/forecasting')
VIZ_DIR = PROJECT_DIR / 'outputs' / 'weekly' / 'visualizations'
PRESENTATION_DIR = PROJECT_DIR / 'presentation'
PRESENTATION_DIR.mkdir(exist_ok=True)

# Colors (dark theme)
DARK_BG = RGBColor(30, 30, 30)
ACCENT_GREEN = RGBColor(46, 204, 113)
ACCENT_BLUE = RGBColor(52, 152, 219)
WHITE = RGBColor(255, 255, 255)
LIGHT_GRAY = RGBColor(200, 200, 200)


def add_title_slide(prs, title, subtitle):
    """Add a title slide"""
    slide_layout = prs.slide_layouts[6]  # Blank
    slide = prs.slides.add_slide(slide_layout)
    
    # Title
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(2.5), Inches(9), Inches(1.5))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(44)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.CENTER
    
    # Subtitle
    txBox2 = slide.shapes.add_textbox(Inches(0.5), Inches(4), Inches(9), Inches(1))
    tf2 = txBox2.text_frame
    p2 = tf2.paragraphs[0]
    p2.text = subtitle
    p2.font.size = Pt(24)
    p2.font.color.rgb = LIGHT_GRAY
    p2.alignment = PP_ALIGN.CENTER
    
    return slide


def add_content_slide(prs, title, bullets, image_path=None):
    """Add a content slide with optional image"""
    slide_layout = prs.slide_layouts[6]  # Blank
    slide = prs.slides.add_slide(slide_layout)
    
    # Title
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(32)
    p.font.bold = True
    p.font.color.rgb = WHITE
    
    # Content area
    if image_path and Path(image_path).exists():
        # Image on right, bullets on left
        content_width = 4.5
        
        # Add image
        slide.shapes.add_picture(
            str(image_path),
            Inches(5), Inches(1.5),
            width=Inches(4.5)
        )
    else:
        content_width = 9
    
    # Bullets
    txBox2 = slide.shapes.add_textbox(Inches(0.5), Inches(1.3), Inches(content_width), Inches(5))
    tf2 = txBox2.text_frame
    tf2.word_wrap = True
    
    for i, bullet in enumerate(bullets):
        if i == 0:
            p = tf2.paragraphs[0]
        else:
            p = tf2.add_paragraph()
        
        p.text = f"• {bullet}"
        p.font.size = Pt(20)
        p.font.color.rgb = LIGHT_GRAY
        p.space_after = Pt(12)
    
    return slide


def add_results_slide(prs, title, metrics):
    """Add a results slide with metrics table"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # Title
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(32)
    p.font.bold = True
    p.font.color.rgb = WHITE
    
    # Metrics as text (simpler than table)
    content = ""
    for metric, value in metrics.items():
        content += f"{metric}: {value}\n\n"
    
    txBox2 = slide.shapes.add_textbox(Inches(1), Inches(1.5), Inches(8), Inches(5))
    tf2 = txBox2.text_frame
    tf2.word_wrap = True
    
    for metric, value in metrics.items():
        p = tf2.add_paragraph()
        p.text = f"{metric}"
        p.font.size = Pt(24)
        p.font.color.rgb = LIGHT_GRAY
        
        p2 = tf2.add_paragraph()
        p2.text = f"    {value}"
        p2.font.size = Pt(36)
        p2.font.bold = True
        p2.font.color.rgb = ACCENT_GREEN
        p2.space_after = Pt(20)
    
    return slide


def add_image_slide(prs, title, image_path, caption=""):
    """Add a slide with full image"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # Title
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(9), Inches(0.6))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = WHITE
    
    # Image
    if Path(image_path).exists():
        slide.shapes.add_picture(
            str(image_path),
            Inches(0.5), Inches(1),
            width=Inches(9), height=Inches(5.5)
        )
    
    # Caption
    if caption:
        txBox2 = slide.shapes.add_textbox(Inches(0.5), Inches(6.7), Inches(9), Inches(0.5))
        tf2 = txBox2.text_frame
        p2 = tf2.paragraphs[0]
        p2.text = caption
        p2.font.size = Pt(14)
        p2.font.color.rgb = LIGHT_GRAY
        p2.alignment = PP_ALIGN.CENTER
    
    return slide


def create_presentation():
    """Create the full presentation"""
    print("Creating PowerPoint presentation...")
    
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)
    
    # ==========================================
    # SLIDE 1: Title
    # ==========================================
    add_title_slide(
        prs,
        "M5 Advanced Time Series Forecasting",
        "Achieving 94.69% Directional Accuracy with Research-Based Techniques\n\nAndrew | Senior Project | Fall 2025"
    )
    
    # ==========================================
    # SLIDE 2: The Challenge
    # ==========================================
    add_content_slide(
        prs,
        "The Challenge",
        [
            "M5 Walmart Dataset: 30,490 products, 5+ years of daily sales",
            "Initial daily forecasting achieved only 66% directional accuracy",
            "Root cause: Intermittent demand with many zero-sale days",
            "Daily noise makes direction prediction nearly random",
            "Challenge: How do we improve prediction accuracy?"
        ]
    )
    
    # ==========================================
    # SLIDE 3: The Insight
    # ==========================================
    add_content_slide(
        prs,
        "The Key Insight",
        [
            "Daily data: 0, 1, 0, 0, 2, 0, 1, 0, 0, 1... (noise)",
            "Weekly data: 4, 5, 3, 6, 4, 5... (clear patterns)",
            "Aggregating to weekly dramatically improves signal-to-noise ratio",
            "Weekly forecasts are more actionable for inventory planning anyway",
            "Applied cutting-edge techniques from November 2025 research papers"
        ]
    )
    
    # ==========================================
    # SLIDE 4: Research Techniques
    # ==========================================
    add_content_slide(
        prs,
        "Research Techniques Implemented",
        [
            "Selective Learning: Downweight noisy/anomalous samples during training",
            "Structured Noise Modeling: Features capturing volatility patterns",
            "Concept Drift Detection: Identify when sales patterns are shifting",
            "Multi-layer Stacking: Context-aware meta-learner ensemble",
            "All techniques from November 2025 academic papers"
        ]
    )
    
    # ==========================================
    # SLIDE 5: Architecture Diagram
    # ==========================================
    add_content_slide(
        prs,
        "System Architecture",
        [
            "Layer 1: Weekly Aggregation (daily → weekly totals)",
            "Layer 2: Advanced Feature Engineering (50+ features)",
            "Layer 3: Base Models - LightGBM, XGBoost, CatBoost (GPU)",
            "Layer 4: Multi-layer Stacking with Ridge Meta-learner",
            "Output: 8-week forecasts with 80%/95% prediction intervals"
        ]
    )
    
    # ==========================================
    # SLIDE 6: Results - The Numbers
    # ==========================================
    add_results_slide(
        prs,
        "🏆 Results",
        {
            "Mean Directional Accuracy": "94.69%",
            "Median Directional Accuracy": "100.00%",
            "Products > 90% Accuracy": "349/500 (70%)",
            "Products > 80% Accuracy": "471/500 (94%)"
        }
    )
    
    # ==========================================
    # SLIDE 7: Before vs After
    # ==========================================
    add_content_slide(
        prs,
        "Improvement Journey",
        [
            "Daily Baseline: 66% directional accuracy",
            "Daily + Hyperparameter Optimization: 66.1% (hit ceiling)",
            "Weekly + Research Techniques: 94.69% (+28.6 percentage points)",
            "Meta-learner improved RMSE by 17%",
            "Ensemble weights: LightGBM (0.60), XGBoost (0.59), CatBoost (-0.39)"
        ]
    )
    
    # ==========================================
    # SLIDE 8: Accuracy Distribution
    # ==========================================
    add_image_slide(
        prs,
        "Directional Accuracy Distribution",
        VIZ_DIR / "dir_accuracy_distribution.png",
        "70% of products achieved >90% directional accuracy"
    )
    
    # ==========================================
    # SLIDE 9: Sample Forecasts
    # ==========================================
    add_image_slide(
        prs,
        "Sample 8-Week Forecasts with Prediction Intervals",
        VIZ_DIR / "sample_forecasts.png",
        "Point forecasts with 80% and 95% confidence bands"
    )
    
    # ==========================================
    # SLIDE 10: RMSE vs Accuracy
    # ==========================================
    if (VIZ_DIR / "rmse_vs_accuracy.png").exists():
        add_image_slide(
            prs,
            "RMSE vs Directional Accuracy",
            VIZ_DIR / "rmse_vs_accuracy.png",
            "Each point is a product; color indicates sales volume"
        )
    
    # ==========================================
    # SLIDE 11: Technical Details
    # ==========================================
    add_content_slide(
        prs,
        "Technical Implementation",
        [
            "Hardware: AMD Ryzen 7 9700X, RTX 5060 Ti (16GB), 16GB RAM",
            "GPU acceleration for XGBoost and CatBoost training",
            "Full pipeline runtime: ~2 hours",
            "500 products × 3 models × 8 weeks = 12,000 forecasts",
            "Python, LightGBM, XGBoost, CatBoost, scikit-learn"
        ]
    )
    
    # ==========================================
    # SLIDE 12: Key Takeaways
    # ==========================================
    add_content_slide(
        prs,
        "Key Takeaways",
        [
            "Data aggregation can be more impactful than model complexity",
            "Current research techniques provide real-world improvements",
            "Selective learning helps models focus on meaningful patterns",
            "Multi-layer ensembles outperform simple averaging",
            "Weekly forecasts are both more accurate AND more actionable"
        ]
    )
    
    # ==========================================
    # SLIDE 13: Future Work
    # ==========================================
    add_content_slide(
        prs,
        "Future Work & Extensions",
        [
            "Implement zero-inflated models for products with sparse sales",
            "Add external features (holidays, promotions, weather)",
            "Explore foundation models (Moirai 2.0, TimesFM)",
            "Real-time drift detection and model retraining",
            "Deploy as API for production inventory planning"
        ]
    )
    
    # ==========================================
    # SLIDE 14: Thank You
    # ==========================================
    add_title_slide(
        prs,
        "Thank You!",
        "Questions?\n\nGitHub: github.com/yourusername/m5-forecasting\nAndrew | Southeastern Louisiana University"
    )
    
    # Save
    output_path = PRESENTATION_DIR / "M5_Forecasting_Presentation.pptx"
    prs.save(output_path)
    print(f"\n✓ Presentation saved to: {output_path}")
    
    return output_path


def main():
    """Main entry point"""
    print("="*60)
    print("CREATING POWERPOINT PRESENTATION")
    print("="*60)
    
    # Install python-pptx if needed
    try:
        from pptx import Presentation
    except ImportError:
        import subprocess
        subprocess.run(['pip', 'install', 'python-pptx'])
        from pptx import Presentation
    
    create_presentation()
    
    print("\n" + "="*60)
    print("PRESENTATION COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()

