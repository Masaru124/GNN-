import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

def draw_fig1():
    # Standard Patent Drawing Sheet: 8.5 x 11 in (or A4 ratio)
    fig, ax = plt.subplots(figsize=(10, 13), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 140)
    ax.axis('off')

    # Color palette: Clean patent black & white / grayscale line art
    edge_c = '#111111'
    box_bg = '#FFFFFF'
    sub_bg = '#F8F9FA'
    txt_c = '#000000'
    arrow_c = '#222222'

    def draw_box(x, y, w, h, title, num, sub_items):
        # Main module container box
        rect = patches.FancyBboxPatch((x, y), w, h,
                                      boxstyle="round,pad=0.5,rounding_size=1.0",
                                      linewidth=1.8, edgecolor=edge_c, facecolor=box_bg)
        ax.add_patch(rect)
        
        # Title bar text
        ax.text(x + w/2, y + h - 2.8, f"{title} ({num})", 
                ha='center', va='center', fontsize=9.5, fontweight='bold', color=txt_c, family='sans-serif')
        
        # Divider line
        ax.plot([x + 1, x + w - 1], [y + h - 4.8, y + h - 4.8], color=edge_c, linewidth=1.0)
        
        # Sub items layout (2 columns or 1 column based on count)
        n = len(sub_items)
        if n <= 4:
            sub_h = (h - 7.5) / n
            for i, (sub_name, sub_num) in enumerate(sub_items):
                sy = y + h - 5.8 - (i + 1) * sub_h + 0.8
                srect = patches.Rectangle((x + 2, sy), w - 4, sub_h - 1.2,
                                          linewidth=1.0, edgecolor=edge_c, facecolor=sub_bg)
                ax.add_patch(srect)
                ax.text(x + w/2, sy + (sub_h - 1.2)/2, f"{sub_name} ({sub_num})",
                        ha='center', va='center', fontsize=7.5, color=txt_c, family='sans-serif')
        else:
            # 2 columns layout
            cols = 2
            rows = (n + 1) // 2
            sub_w = (w - 5) / 2
            sub_h = (h - 7.5) / rows
            for i, (sub_name, sub_num) in enumerate(sub_items):
                r = i // 2
                c = i % 2
                sx = x + 1.8 + c * (sub_w + 1.4)
                sy = y + h - 5.8 - (r + 1) * sub_h + 0.8
                srect = patches.Rectangle((sx, sy), sub_w, sub_h - 1.2,
                                          linewidth=1.0, edgecolor=edge_c, facecolor=sub_bg)
                ax.add_patch(srect)
                ax.text(sx + sub_w/2, sy + (sub_h - 1.2)/2, f"{sub_name} ({sub_num})",
                        ha='center', va='center', fontsize=7.0, color=txt_c, family='sans-serif')

    # Modules definitions:
    # 100: Crystal Data Ingestion & Representation Module
    m100_sub = [
        ("CIF / POSCAR Parser", 110),
        ("Chemical Formula Extractor", 120),
        ("Fractional & Lattice Extractor", 130),
        ("Space Group & Symmetry Unit", 140),
        ("Elemental Featurizer (dv=123)", 150),
        ("Periodic Boundary Generator", 160),
        ("Material DB Interface", 170)
    ]
    
    # 200: Multi-Scale Periodic Graph Construction Module
    m200_sub = [
        ("Multi-Radius Search (4, 6, 8 Å)", 210),
        ("Min Image Displacement Calc", 220),
        ("Gaussian RBF Expansion (de=50)", 230),
        ("1-WL Collision Resolution Unit", 240),
        ("Periodic Edge Index Compiler", 250),
        ("Multi-Scale Graph Tensors", 260)
    ]

    # 300: Hierarchical GNN Feature Extraction Module
    m300_sub = [
        ("Node Embedding Projection", 310),
        ("Scale-1 (4.0 Å) NNConv Unit", 320),
        ("Scale-2 (6.0 Å) NNConv Unit", 330),
        ("Scale-3 (8.0 Å) NNConv Unit", 340),
        ("Edge Filter Weight Generator", 350),
        ("Batch Norm & Activation", 360),
        ("Invariant Pooling Unit", 370),
        ("Multi-Scale Vectors (h1,h2,h3)", 380)
    ]

    # 400: Cross-Scale Attention Fusion Module
    m400_sub = [
        ("Query Projection (from h1)", 410),
        ("Key/Value Projection ([h1,h2,h3])", 420),
        ("Multi-Head Attention Engine", 430),
        ("Softmax Scale-Weight Normalizer", 440),
        ("Weighted Fusion Aggregator", 450),
        ("Residual Add & Norm Unit", 460)
    ]

    # 500: Evidential Property Prediction & Calibration Module
    m500_sub = [
        ("Latent Regression Layers", 510),
        ("NIG Parameter Unit (γ,v,α,β)", 520),
        ("Epistemic Uncertainty Unit", 530),
        ("Aleatoric Uncertainty Unit", 540),
        ("Split-Conformal Calibrator", 550),
        ("Calibrated Interval Generator", 560)
    ]

    # 600: Multi-Tier Screening & Automated DFT Validation Module
    m600_sub = [
        ("Tier 1 Pareto Filter (E_hull)", 610),
        ("Tier 2 Delta-ML Bandgap Unit", 620),
        ("Quantum ESPRESSO Input Gen", 630),
        ("Ab Initio SCF & Relax (pw.x)", 640),
        ("Phonon Stability Engine (ph.x)", 650),
        ("Candidate Ranking & Export", 660)
    ]

    # 700: System Support & Deployment Module
    m700_sub = [
        ("Interactive 3D Visualizer UI", 710),
        ("Screening DB & CIF Store", 720),
        ("Active Learning Retraining", 730),
        ("GPU VRAM Dynamic Scheduler", 740),
        ("FastAPI Server & Container", 750)
    ]

    # Layout Coordinates:
    # 2 columns of 3 main pipelined modules, and Module 700 across the bottom
    col1_x = 4
    col2_x = 52
    w = 44

    # Top row
    draw_box(col1_x, 108, w, 24, "Crystal Data Ingestion Module", 100, m100_sub)
    draw_box(col2_x, 108, w, 24, "Multi-Scale Graph Construction", 200, m200_sub)

    # Middle row 1
    draw_box(col1_x, 76, w, 26, "Hierarchical GNN Feature Extractor", 300, m300_sub)
    draw_box(col2_x, 76, w, 26, "Cross-Scale Attention Fusion", 400, m400_sub)

    # Middle row 2
    draw_box(col1_x, 44, w, 26, "Evidential Prediction & Conformal UQ", 500, m500_sub)
    draw_box(col2_x, 44, w, 26, "Multi-Tier Screening & DFT Validation", 600, m600_sub)

    # Bottom Module: 700 System Support Module
    draw_box(col1_x, 15, 92, 23, "System Support, Hardware Optimization & Deployment Module", 700, m700_sub)

    # Connective Flow Arrows (Patent Line Art)
    kw_arrow = dict(arrowstyle='->', lw=1.8, color=arrow_c)
    
    # 100 -> 200 (horizontal across top)
    ax.annotate('', xy=(col2_x, 120), xytext=(col1_x + w, 120), arrowprops=kw_arrow)
    
    # 200 -> 300 (down and left)
    ax.annotate('', xy=(col1_x + w/2, 102), xytext=(col2_x + w/2, 108),
                arrowprops=dict(arrowstyle='->', lw=1.6, color=arrow_c,
                                connectionstyle="angle,angleA=-90,angleB=0,rad=3"))
    
    # 300 -> 400 (horizontal across middle)
    ax.annotate('', xy=(col2_x, 89), xytext=(col1_x + w, 89), arrowprops=kw_arrow)
    
    # 400 -> 500 (down and left)
    ax.annotate('', xy=(col1_x + w/2, 70), xytext=(col2_x + w/2, 76),
                arrowprops=dict(arrowstyle='->', lw=1.6, color=arrow_c,
                                connectionstyle="angle,angleA=-90,angleB=0,rad=3"))
    
    # 500 -> 600 (horizontal across middle-low)
    ax.annotate('', xy=(col2_x, 57), xytext=(col1_x + w, 57), arrowprops=kw_arrow)

    # Interfacing bidirectional dashed lines between Support Module 700 and Pipelined Modules
    ax.plot([50, 50], [38, 44], color='#666666', linestyle='--', linewidth=1.4)
    ax.plot([26, 26], [38, 44], color='#666666', linestyle='--', linewidth=1.4)
    ax.plot([74, 74], [38, 44], color='#666666', linestyle='--', linewidth=1.4)

    # Output annotation
    ax.text(col2_x + w/2, 40, "Screened & DFT-Validated Materials Report",
            ha='center', va='top', fontsize=8.0, fontweight='bold', color=txt_c)

    # Figure label at bottom center (Mandatory Patent standard)
    ax.text(50, 6, "FIG. 1", ha='center', va='center', fontsize=14, fontweight='bold', color=txt_c)

    plt.tight_layout()
    img_path = "mat_screen_fig1_patent.png"
    plt.savefig(img_path, dpi=220, facecolor='white', bbox_inches='tight')
    plt.close()
    print("Saved FIG. 1 diagram to", img_path)

if __name__ == '__main__':
    draw_fig1()
