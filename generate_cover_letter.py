import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

def create_cover_letter():
    doc = docx.Document()
    
    # Page setup - Standard A4 with 1-inch margins
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    
    # Helper to add styled paragraphs
    def add_p(text="", align=WD_ALIGN_PARAGRAPH.LEFT, space_before=0, space_after=6, line_spacing=1.15):
        p = doc.add_paragraph()
        p.alignment = align
        pf = p.paragraph_format
        pf.space_before = Pt(space_before)
        pf.space_after = Pt(space_after)
        pf.line_spacing = line_spacing
        if text:
            r = p.add_run(text)
            r.font.name = 'Times New Roman'
            r.font.size = Pt(11)
        return p

    # 1. Header / Sender Information - Matharishwa S as Lead Author & Submitter
    p_header = add_p(space_after=2)
    r = p_header.add_run("Matharishwa S\n")
    r.bold = True
    r.font.name = 'Times New Roman'
    r.font.size = Pt(11)
    
    r2 = p_header.add_run(
        "Lead Researcher & Submitting Author\n"
        "Department of Computer Science and Engineering (Data Science)\n"
        "AMC Engineering College, Bannerghatta Main Road, Kalkere\n"
        "Bengaluru, Karnataka, India - 560083\n"
        "Email: anithamatharisw110@gmail.com | Phone: +91 84313 89153\n"
    )
    r2.font.name = 'Times New Roman'
    r2.font.size = Pt(10)
    r2.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

    # Date
    p_date = add_p("October 9, 2026", space_before=6, space_after=12)

    # 2. Addressee / Journal Information
    p_to = add_p(space_after=12)
    r_to1 = p_to.add_run("To:\n")
    r_to1.bold = True
    r_to1.font.name = 'Times New Roman'
    r_to1.font.size = Pt(11)
    
    r_to2 = p_to.add_run(
        "The Editors-in-Chief / Editorial Board\n"
        "Computational Materials Science\n"
        "Elsevier B.V.\n"
    )
    r_to2.font.name = 'Times New Roman'
    r_to2.font.size = Pt(11)

    # Subject Line
    p_sub = add_p(space_before=6, space_after=12)
    r_sub = p_sub.add_run("SUBJECT: Submission of Original Research Article - \"MatScreen AI: A Multi-Scale Graph Neural Network Framework with Evidential Uncertainty Quantification and Ensemble-MLIP Cross-Validation for Reliability-First Materials Discovery\"")
    r_sub.bold = True
    r_sub.font.name = 'Times New Roman'
    r_sub.font.size = Pt(11)

    # Salutation
    add_p("Dear Editors-in-Chief and Esteemed Editorial Board,", space_after=8)

    # Opening Paragraph
    p_intro = add_p(
        "On behalf of myself and my co-authors (Matharishwa S, Bichitra Behera, Bharath S, Khushi Kalpesh Joshi, "
        "and Dr. VijayKumar K), I am pleased to submit our original research manuscript entitled "
        "\"MatScreen AI: A Multi-Scale Graph Neural Network Framework with Evidential Uncertainty Quantification "
        "and Ensemble-MLIP Cross-Validation for Reliability-First Materials Discovery\" for consideration for publication "
        "as a regular research paper in Computational Materials Science.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=8
    )

    # Motivation & Scope
    p_body1 = add_p(
        "Machine learning models, particularly Crystal Graph Neural Networks (GNNs), have become indispensable tools for "
        "pre-screening vast compositional and structural spaces prior to costly density functional theory (DFT) calculations. "
        "However, standard GNN architectures routinely fail silently: when evaluated on out-of-distribution (OOD) crystal phases, "
        "they emit uncalibrated point predictions with unwarranted confidence. In high-throughput discovery pipelines, these false "
        "positives waste critical supercomputing allocations and synthesis budgets. Our manuscript introduces MatScreen AI, a "
        "reliability-first screening framework engineered specifically to resolve this vulnerability through a multi-tier, "
        "uncertainty-guided architecture that couples fast topological deep learning with independent interatomic potential validation "
        "and automated quantum simulation.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=8
    )

    # Key Scientific Highlights
    p_hi_title = add_p("The key scientific and methodological contributions of this work include:", space_after=4)
    p_hi_title.runs[0].bold = True

    highlights = [
        ("Multi-Scale Periodic Crystal Representation: ",
         "Rather than relying on a single fixed interaction radius that suffers from 1-Weisfeiler-Lehman (1-WL) graph isomorphism "
         "collisions, our architecture deploys three parallel NNConv encoders operating across 4 Å, 6 Å, and 8 Å radial cutoffs, "
         "adaptively integrated via cross-scale multi-head attention to balance short-range coordination chemistry against extended network packing."),
        
        ("Disentangled Evidential Uncertainty & Conformal Calibration: ",
         "The prediction head is parameterized under Deep Evidential Regression (DER) to output a Normal-Inverse-Gamma posterior, "
         "separating aleatoric data noise from epistemic model uncertainty in a single forward pass without ensemble overhead. "
         "These intervals are calibrated via nested leave-one-fold-out split-conformal inference, guaranteeing 89.6% empirical coverage "
         "at a 90% nominal target on a 50,000-structure Materials Project benchmark under a strict out-of-distribution SOAP-LOCO split (MAE = 0.0906 eV/atom vs. 0.1962 eV/atom for zero-shot ALIGNN)."),
        
        ("Ensemble-MLIP Cross-Validation Gating: ",
         "Promoted candidates are subjected to an orthogonal physical cross-validation gate using two universal machine-learned "
         "interatomic potentials (CHGNet and MACE). Uncorrelated disagreement between independent potential formulations triggers "
         "mandatory DFT referral, successfully placing 98.3% of ambiguous pairs in high-confidence agreement at 3.2 meV/atom disagreement."),
        
        ("Automated Quantum Mechanical Validation Tier: ",
         "A local Quantum ESPRESSO engine provides automated PBE electronic relaxations, Δ-ML bandgap corrections (rectifying PBE "
         "underestimation with domain-aware rejection), hybrid r²SCAN/HSE06 checks, and DFPT phonon dynamical matrix stability verification.")
    ]

    for title, text in highlights:
        p_item = add_p(space_after=4)
        p_item.paragraph_format.left_indent = Inches(0.25)
        r_t = p_item.add_run("•  " + title)
        r_t.bold = True
        r_t.font.name = 'Times New Roman'
        r_t.font.size = Pt(10.5)
        r_d = p_item.add_run(text)
        r_d.font.name = 'Times New Roman'
        r_d.font.size = Pt(10.5)

    # Fit for Computational Materials Science
    add_p(
        "We believe our findings are of immediate relevance to the readership of Computational Materials Science, as the "
        "manuscript addresses the critical intersection of rigorous machine learning methodologies, computational physics, and "
        "scalable high-throughput crystal discovery pipelines.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=6, space_after=8
    )

    # Mandatory Declarations
    p_dec_title = add_p("In accordance with Elsevier editorial guidelines, we confirm the following:", space_after=4)
    p_dec_title.runs[0].bold = True

    declarations = [
        "This manuscript is an original work that has not been published previously and is not under consideration for publication elsewhere, in whole or in part.",
        "All authors have reviewed and approved the final manuscript and mutually agree to its submission to Computational Materials Science.",
        "Competing Interests: The authors confirm that there are no competing financial or non-financial interests, commercial affiliations, or personal relationships that could have appeared to influence the work reported in this paper.",
        "Generative AI Disclosure: Generative AI tools were utilized strictly for language refinement, formatting, and drafting assistance with full oversight, review, and verification by the human authors. All scientific conceptualization, algorithmic design, model implementations, and benchmark data analysis were conceived and validated directly by the authors."
    ]

    for dec in declarations:
        p_d = add_p(space_after=4)
        p_d.paragraph_format.left_indent = Inches(0.25)
        r_bull = p_d.add_run("1.  " if dec.startswith("This") else ("2.  " if dec.startswith("All") else ("3.  " if dec.startswith("Competing") else "4.  ")))
        r_bull.bold = True
        r_bull.font.name = 'Times New Roman'
        r_bull.font.size = Pt(10.5)
        r_txt = p_d.add_run(dec)
        r_txt.font.name = 'Times New Roman'
        r_txt.font.size = Pt(10.5)

    # Suggested Reviewers
    p_rev_title = add_p("Suggested Independent Peer Reviewers:", space_before=6, space_after=4)
    p_rev_title.runs[0].bold = True

    reviewers = [
        ("Dr. Tian Xie", "Microsoft Research AI4Science / MIT", "tianxie@mit.edu", "Expertise: Crystal Graph Neural Networks (CGCNN), graph architectures for materials science"),
        ("Dr. Kamal Choudhary", "National Institute of Standards and Technology (NIST)", "kamal.choudhary@nist.gov", "Expertise: Atomistic line graph neural networks (ALIGNN), Materials Project benchmarking"),
        ("Dr. Chi Chen", "Materials Science and Engineering, UC San Diego", "chc011@eng.ucsd.edu", "Expertise: Machine learning interatomic potentials, graph neural network representations (MEGNet, CHGNet)"),
        ("Prof. Shyue Ping Ong", "Department of NanoEngineering, UC San Diego", "ongsp@ucsd.edu", "Expertise: High-throughput first-principles computations, materials discovery frameworks, M3GNet")
    ]

    for name, affil, email, expert in reviewers:
        p_r = add_p(space_after=3)
        p_r.paragraph_format.left_indent = Inches(0.25)
        r_n = p_r.add_run(f"•  {name} ")
        r_n.bold = True
        r_n.font.name = 'Times New Roman'
        r_n.font.size = Pt(10)
        r_info = p_r.add_run(f"({affil}) - Email: {email}\n   Field of Expertise: {expert}")
        r_info.font.name = 'Times New Roman'
        r_info.font.size = Pt(10)

    # Closing
    add_p(
        "Thank you very much for your time, consideration, and the handling of our manuscript. "
        "We look forward to receiving the reviewers' feedback.",
        space_before=8, space_after=12
    )

    p_sign = add_p(space_after=2)
    p_sign.add_run("Sincerely,\n\n").font.name = 'Times New Roman'
    r_sname = p_sign.add_run("Matharishwa S\n")
    r_sname.bold = True
    r_sname.font.name = 'Times New Roman'
    r_sname.font.size = Pt(11)
    
    r_sdes = p_sign.add_run(
        "Lead Researcher & Submitting Author\n"
        "Department of Computer Science and Engineering (Data Science)\n"
        "AMC Engineering College, Bengaluru, Karnataka, India\n"
        "Email: anithamatharisw110@gmail.com | Phone: +91 84313 89153\n"
    )
    r_sdes.font.name = 'Times New Roman'
    r_sdes.font.size = Pt(10.5)

    # Save document
    out_path = 'Cover_Letter_Computational_Materials_Science.docx'
    doc.save(out_path)
    print(f"Saved cover letter to {out_path} with Matharishwa S as lead author!")

if __name__ == '__main__':
    create_cover_letter()
