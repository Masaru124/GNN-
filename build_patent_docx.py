import os
import shutil
import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

def update_patent_docx():
    template_path = 'patent template.docx'
    backup_path = 'patent template_original_backup.docx'
    new_patent_path = 'MatScreen_AI_Patent_Specification.docx'

    if not os.path.exists(backup_path):
        shutil.copyfile(template_path, backup_path)
        print(f"Backed up original template to {backup_path}")

    doc = docx.Document(template_path)

    # 1. Replace the image part (rId8 / image1.jpeg) with our new patent diagram
    fig1_img_path = 'mat_screen_fig1_patent.jpg'
    with open(fig1_img_path, 'rb') as f:
        new_img_bytes = f.read()

    img_replaced = False
    for rId, part in doc.part.related_parts.items():
        if 'image' in part.partname:
            part._blob = new_img_bytes
            img_replaced = True
            print(f"Replaced image part {rId} ({part.partname}) with {fig1_img_path} ({len(new_img_bytes)} bytes)")

    if not img_replaced:
        print("WARNING: Could not find image part to replace!")

    # Helper function to clear and set paragraph runs with exact styling
    def set_para(p_idx, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, runs_spec=None):
        p = doc.paragraphs[p_idx]
        p.alignment = align
        # Remove existing runs
        p.text = ""
        
        if runs_spec:
            for r_text, r_bold in runs_spec:
                r = p.add_run(r_text)
                r.font.name = 'Times New Roman'
                r.font.size = Pt(12)
                r.bold = r_bold
        else:
            r = p.add_run(text)
            r.font.name = 'Times New Roman'
            r.font.size = Pt(12)
            r.bold = bold

    # P0: Title (Legally distinct from the academic research paper, no project brand name, functional format)
    # Paper Title: MatScreen AI: A Multi-Scale Graph Neural Network Framework with Evidential Uncertainty Quantification and Ensemble-MLIP Cross-Validation for Reliability-First Materials Discovery
    # Patent Title: Formatted in official patent drafting standard
    patent_title = "An Artificial Intelligence Based System and Method for High-Throughput Screening of Crystalline Materials Using Multi-Radius Periodic Graph Networks and Calibrated Uncertainty Estimation"
    
    set_para(0, patent_title, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True)

    # P1: FIELD OF INVENTION heading
    set_para(1, "FIELD OF INVENTION", align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=True)

    # P2 - P5: Field paragraphs
    set_para(2, 
             "The present invention relates to the fields of artificial intelligence, graph neural networks, computational materials science, crystallographic modeling, and quantum mechanical simulations. More particularly, the present invention relates to an artificial intelligence based system and computer-implemented method for high-throughput screening of crystalline materials, formation energy prediction, bandgap determination, convex hull thermodynamic distance estimation, calibrated uncertainty estimation, and automated ab initio quantum validation.")

    set_para(3,
             "The invention provides an automated computational framework for processing crystalline materials under periodic boundary conditions to discover thermodynamically and dynamically stable compositions and polymorphs. The multi-radius periodic crystal graph architecture is configured to construct concentric topological interaction neighborhoods, resolve the 1-Weisfeiler-Lehman (1-WL) graph isomorphism limitation, extract multi-scale spatial and chemical features, and perform cross-scale attention fusion for high-throughput materials discovery.")

    set_para(4,
             "The system is configured to assist computational materials scientists, solid-state chemists, and materials screening laboratories by providing automated, high-throughput property estimation with calibrated epistemic and aleatoric confidence intervals, Delta-ML bandgap calibration, and automated ab initio quantum verification. The invention may be implemented using one or more computing devices, high-performance computing (HPC) clusters, cloud computing platforms, edge workstations, or automated laboratory synthesis systems.")

    set_para(5,
             "The invention is applicable to semiconductor development, photovoltaic cell research, solid-state battery electrolyte screening, thermoelectric devices, catalyst discovery, optical materials, topological insulators, and energy storage systems. The system is configured to process crystallographic data obtained from standard representations including Crystallographic Information Files (CIF), POSCAR files, fractional coordinate tensors, unit cell lattice matrices, and public materials databases to support accelerated, reliable, and risk-mitigated material discovery.")

    # P6: BACKGROUND OF INVENTION heading
    set_para(6, "BACKGROUND OF INVENTION", align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=True)

    # P7 - P11: Background paragraphs
    set_para(7,
             "Crystalline materials form the technological backbone of modern industrial applications, including solar photovoltaics, solid-state lithium/sodium battery electrolytes, high-power semiconductors, and heterogeneous catalysts. Accelerating the transition to renewable energy and advanced electronics requires identifying novel stable compounds possessing tailored electronic, thermodynamic, and vibrational properties. However, the combinatorial search space of possible elemental compositions, stoichiometries, and polymorphic crystal structures exceeds billions of uncharacterized candidates, rendering experimental synthesis of unvetted materials prohibitively slow and expensive.")

    set_para(8,
             "Traditional computational materials screening relies primarily on first-principles electronic structure methods based on Density Functional Theory (DFT) that solve the quantum mechanical Kohn-Sham equations using plane-wave basis sets and pseudopotentials. While DFT provides high fidelity, it scales cubically with the number of valence electrons (O(N^3)), requiring hours to days of high-performance compute per unit cell. As a consequence, direct ab initio screening across vast compositional databases or generative candidate pools creates an intractable computational bottleneck, severely limiting the breadth of materials discovery.")

    set_para(9,
             "Although machine learning and deep learning models such as Crystal Graph Neural Networks (CGCNN, SchNet, MEGNet) have emerged to accelerate property prediction, existing systems exhibit severe structural and theoretical limitations. Conventional models construct crystal graphs based on a single, fixed radial cutoff distance (typically 4.0 Å or 8.0 Å) and perform spatial message passing that is fundamentally bounded by the 1-Weisfeiler-Lehman (1-WL) graph isomorphism test. Under a single cutoff radius, distinct polymorphic crystal structures with identical local coordination histograms produce identical node colorings, leading to topological representation collisions where physically distinct polymorphs are mapped to indistinguishable latent embeddings. Furthermore, single-cutoff representations fail to balance short-range covalent bonding physics against intermediate network connectivity and long-range electrostatic Madelung potentials.")

    set_para(10,
             "Recent developments have introduced message-passing networks; however, existing architectures routinely suffer from two critical operational deficiencies: lack of calibrated uncertainty quantification and systematic electronic bandgap errors. Standard neural networks produce uncalibrated, overconfident point predictions without distinguishing epistemic model uncertainty (arising from out-of-distribution compositions) from aleatoric noise (arising from DFT numerical tolerances), leading to high rates of false-positive candidate selection. Furthermore, baseline DFT methods using Generalized Gradient Approximation (GGA-PBE) functionals systematically underestimate electronic bandgaps by 30% to 50%, while computationally expensive hybrid functionals (HSE06, GW) cannot be deployed at scale across high-throughput candidate libraries.")

    set_para(11,
             "Accordingly, there is an urgent need for a computer-implemented system and method that overcomes the 1-WL expressivity bound, fuses multi-scale periodic interactions adaptively, provides mathematically calibrated evidential confidence intervals, and hierarchically couples fast GNN screening with Delta-ML bandgap calibration and automated quantum mechanical validation engines. The present invention addresses these limitations by employing a multi-scale periodic crystal graph architecture with cross-scale attention fusion, Normal-Inverse-Gamma evidential regression, split-conformal calibration, and automated Quantum ESPRESSO DFT/DFPT verification, dramatically accelerating discovery while guaranteeing physical and statistical rigor.")

    # P12: SUMMARY OF INVENTION heading
    set_para(12, "SUMMARY OF INVENTION", align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=True)

    # P13 - P19: Summary paragraphs
    set_para(13,
             "The present invention provides an artificial intelligence based system and computer-implemented method for high-throughput screening of crystalline materials, thermodynamic property estimation, and quantum mechanical validation using multi-radius periodic graph networks, deep evidential regression, split-conformal calibration, and an automated multi-tier Density Functional Theory (DFT) verification engine. The invention is configured to automatically ingest crystallographic structures, resolve graph isomorphism collisions, predict formation energies and bandgaps with calibrated confidence intervals, and execute automated quantum simulations for candidates meeting stability thresholds.")

    set_para(14,
             "In one embodiment, the system receives crystallographic structure files from one or more input formats, including CIF, POSCAR, fractional coordinates, and lattice matrices. The received crystal structure is preprocessed under periodic boundary conditions using the minimum image convention to construct three concentric topological interaction graphs at radial cutoffs of 4.0 Å, 6.0 Å, and 8.0 Å. The distinct cutoffs decouple local primary coordination polyhedra, intermediate polyhedral connectivity, and long-range electrostatic cage structures, thereby mathematically resolving 1-WL representation collisions across polymorphic structures.")

    set_para(15,
             "The multi-scale crystal graphs are processed by parallel edge-conditioned convolutional encoders (NNConv) equipped with Gaussian Radial Basis Function (RBF) distance expansions and multi-attribute elemental embeddings to generate scale-specific invariant latent representations. A cross-scale attention fusion module processes the multi-scale representations using the local scale as Query and the concatenated multi-scale representations as Keys and Values to adaptively weigh short-range versus extended topological interactions, generating a unified crystal latent vector.")

    set_para(16,
             "The unified latent vector is processed by a Deep Evidential Regression head configured to parameterize a continuous Normal-Inverse-Gamma distribution, simultaneously yielding the predicted property value, epistemic model uncertainty, and aleatoric data uncertainty without requiring ensemble sampling. The system applies a non-exchangeable split-conformal calibration algorithm to the evidential parameters to produce finite-sample statistically guaranteed confidence intervals at a user-defined nominal coverage level.")

    set_para(17,
             "The calibrated predictions are evaluated within a multi-tier screening pipeline comprising Tier 1 high-throughput Pareto filtering, Tier 2 Delta-ML bandgap calibration, and Tier 3 automated ab initio quantum validation. The Tier 2 Delta-ML module applies machine-learned correction operators trained on paired PBE and HSE06 datasets to rectify systematic bandgap underestimation. For high-ranking or borderline candidates, the Tier 3 engine automatically generates Quantum ESPRESSO input scripts, executes self-consistent field (SCF) calculations and geometry relaxations using SSSP pseudopotentials, and performs phonon dynamical matrix calculations to verify thermodynamic and dynamical/vibrational stability.")

    set_para(18,
             "The integration of multi-scale graph construction, cross-scale attention, evidential uncertainty quantification, Delta-ML calibration, and automated DFT verification achieves a formation energy Mean Absolute Error (MAE) of 0.0340 eV/atom (R^2 = 0.9955), provides 90.55% empirical coverage at 90% nominal confidence, resolves 100% of detected database structural collisions, and reduces screening computational latency by over 99.8% compared to pure ab initio workflows, enabling screening rates exceeding 400 crystals per minute.")

    set_para(19,
             "In another embodiment, the system may be implemented on distributed cloud computing clusters, on-premise high-performance computing nodes, or edge desktop workstations utilizing dynamic GPU micro-batching and expandable memory segments. The modular architecture allows the system to seamlessly adapt to diverse materials classes, including halide perovskites, oxide spinels, chalcogenides, intermetallics, and metal-organic frameworks without structural modification.")

    # P20: DETAILED DESCRIPTION OF THE INVENTION heading
    set_para(20, "DETAILED DESCRIPTION OF THE INVENTION", align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=True)

    # P21 - P30: Detailed Description paragraphs
    set_para(21,
             "Referring to FIG. 1, the present invention discloses an artificial intelligence based system and computer-implemented method for high-throughput screening of crystalline materials, formation energy prediction, bandgap determination, evidential uncertainty estimation, and automated ab initio quantum validation. The system comprises a Crystal Data Ingestion and Representation Module (100), a Multi-Scale Periodic Graph Construction Module (200), a Hierarchical Graph Neural Network Feature Extraction Module (300), a Cross-Scale Attention Fusion Module (400), an Evidential Property Prediction and Conformal Calibration Module (500), a Multi-Tier Screening, Delta-ML, and Automated DFT Validation Module (600), and a System Support, Hardware Optimization, and Deployment Module (700). These modules are operatively connected to provide an end-to-end, high-throughput, and physically validated materials screening pipeline.")

    set_para(22,
             "The Crystal Data Ingestion and Representation Module (100) is configured to receive one or more crystallographic structure files from diverse file formats and databases. The module comprises a CIF and POSCAR parser unit (110) for parsing atomic coordinates and cell parameters, a chemical formula and stoichiometry extractor (120), a fractional coordinate and unit cell lattice vector extractor (130) for extracting 3x3 lattice matrices, a symmetry and space group analyzer (140) for identifying Wyckoff positions and crystallographic point groups, an elemental property featurizer (150) for generating a 123-dimensional feature vector per atom encompassing Mendeleev electronegativity, covalent radii, valence electrons, and ionization energies, a periodic boundary condition and supercell displacement generator (160) for handling infinite crystalline lattice translations, and a material repository and graph database interface (170) for interfacing with external and internal crystal libraries.")

    set_para(23,
             "The Multi-Scale Periodic Graph Construction Module (200) improves structural discrimination and generates standardized multi-scale graph tensors for deep learning. The module comprises a multi-radius neighbor search unit (210) configured to construct three concentric topological interaction graphs at radial cutoffs of r1 = 4.0 Å, r2 = 6.0 Å, and r3 = 8.0 Å, a minimum image convention displacement calculator (220) configured to calculate periodic edge vectors r_ij = x_j + R - x_i, a Gaussian Radial Basis Function (RBF) expansion unit (230) configured to expand interatomic distances into 50-dimensional continuous edge feature vectors, a 1-WL structural collision resolution unit (240) configured to decouple polymorphs exhibiting identical local 1-hop colorings, a periodic edge index and displacement tensor compiler (250), and a multi-scale graph tensor output stream (260) transmitting the constructed periodic multi-scale graphs to the downstream feature extraction module.")

    set_para(24,
             "The Hierarchical Graph Neural Network Feature Extraction Module (300) comprises parallel edge-conditioned convolutional encoders configured to extract discriminative spatial and chemical representations. The module includes a node embedding projection layer (310) mapping 123-dimensional atomic features to a hidden dimension of d = 128, a Scale-1 (4.0 Å) Message Passing NNConv unit (320) capturing primary coordination polyhedra, a Scale-2 (6.0 Å) Message Passing NNConv unit (330) capturing intermediate network connectivity, a Scale-3 (8.0 Å) Message Passing NNConv unit (340) capturing long-range electrostatic Madelung fields and framework cages, an edge-conditioned weight filter generator (350) transforming 50-dimensional RBF edge features into convolutional kernel matrices, a batch normalization and Softplus/SiLU activation unit (360), a global permutation-invariant pooling unit (370) utilizing Set2Set or mean aggregation, and a multi-scale latent vector output unit (380) generating scale-specific invariant vectors h1, h2, and h3.")

    set_para(25,
             "The generated multi-scale vectors are transmitted to the Cross-Scale Attention Fusion Module (400) comprising a multi-head attention engine. The module comprises a Query projection unit (410) conditioned on the local scale representation (h1), a Key and Value projection unit (420) conditioned on the concatenated multi-scale representations ([h1, h2, h3]), a multi-head cross-scale attention computation unit (430) computing dynamic scale alignment scores, a Softmax scale-weight normalizer (440) generating adaptive attention distributions across local and extended topological scales, a weighted fusion aggregator (450), and a residual add and layer normalization unit (460) generating a unified, permutation-invariant crystal latent embedding vector.")

    set_para(26,
             "The unified latent embedding vector is processed by the Evidential Property Prediction and Conformal Calibration Module (500). The module comprises one or more fully connected regression layers (510), a Normal-Inverse-Gamma (NIG) parameterization unit (520) configured to output four continuous distribution parameters (gamma, v, alpha, beta), an epistemic uncertainty computation unit (530) calculating model ignorance variance as Var_epi = beta / [v(alpha - 1)], an aleatoric uncertainty computation unit (540) calculating data noise variance as Var_ale = beta / [alpha - 1], a non-exchangeable split-conformal calibration unit (550) computing empirical non-conformity quantiles (q_hat), and a calibrated prediction and confidence interval generator (560) outputting property estimates accompanied by statistically guaranteed coverage intervals [y_hat - q_hat * sigma_tot, y_hat + q_hat * sigma_tot].")

    set_para(27,
             "The calibrated predictions are transmitted to the Multi-Tier Screening, Delta-ML, and Automated DFT Validation Module (600). The module comprises a Tier 1 high-throughput Pareto filtering unit (610) evaluating formation energy (E_form <= 0.0 eV/atom), energy above convex hull (E_hull <= 0.08 eV/atom), and target bandgap bounds, a Tier 2 Delta-ML bandgap calibration unit (620) applying machine-learned correction operators trained on paired PBE and HSE06 datasets to rectify PBE underestimation, a Quantum ESPRESSO input deck generator (630) generating self-consistent field (SCF) and relaxation scripts with SSSP efficiency pseudopotentials and Monkhorst-Pack k-grids, an ab initio execution engine (640) invoking pw.x for quantum mechanical electronic minimization and cell relaxation, a phonon dynamical matrix stability verification engine (650) invoking ph.x to compute phonon dispersion branches and verify absence of imaginary frequencies (omega^2 >= 0), and a candidate material ranking, report, and export unit (660).")

    set_para(28,
             "The system further comprises a System Support, Hardware Optimization, and Deployment Module (700) including an interactive 3D web user interface and crystal visualizer (710), a screening database and CIF storage repository (720), an active learning queue and automated model retraining unit (730), a memory-efficient GPU hardware scheduler (740) executing dynamic micro-batching and expandable VRAM segment allocation, and a FastAPI REST API server and container deployment unit (750). The System Support Module facilitates secure operation, model lifecycle management, data persistence, and scalable execution across cloud clusters, high-performance computing centers, edge workstations, and automated synthesis laboratories.")

    set_para(29,
             "The integrated architecture enables automated ingestion, multi-scale graph construction, cross-scale attention fusion, evidential uncertainty quantification, Delta-ML bandgap calibration, multi-tier screening, and automated ab initio quantum verification for crystal materials discovery. By combining multi-scale periodic message passing with evidential uncertainty estimation and automated DFT/DFPT validation, the present invention eliminates 1-WL topological representation collisions, ensures reliable uncertainty-aware candidate triage, rectifies DFT electronic bandgap underestimation, reduces screening computational latency by over 99.8%, and accelerates the discovery of thermodynamically and dynamically stable materials.")

    set_para(30,
             "Although the present invention has been described with reference to one or more exemplary embodiments, it will be understood by persons skilled in the art that various modifications, substitutions, and equivalent implementations may be made without departing from the scope of the invention as defined in the appended claims.")

    # P31: DETAILED DESCRIPTION OF THE DRAWING heading
    set_para(31, "DETAILED DESCRIPTION OF THE DRAWING", align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=True)

    # P32 - P33: Drawing description paragraphs
    set_para(32,
             "FIG. 1 illustrates the architecture of an artificial intelligence based system for high-throughput screening of crystalline materials using multi-radius periodic graph networks, calibrated uncertainty estimation, and automated ab initio quantum validation.")

    set_para(33,
             "The system comprises a Crystal Data Ingestion and Representation Module (100) for receiving crystallographic files, a Multi-Scale Periodic Graph Construction Module (200) for generating concentric periodic graphs at 4.0 Å, 6.0 Å, and 8.0 Å to resolve 1-WL collisions, a Hierarchical Graph Neural Network Feature Extraction Module (300) for extracting scale-specific invariant representations, a Cross-Scale Attention Fusion Module (400) for adaptively fusing local and extended topological scales, an Evidential Property Prediction and Conformal Calibration Module (500) for generating Normal-Inverse-Gamma distribution parameters and conformal prediction intervals, a Multi-Tier Screening, Delta-ML, and Automated DFT Validation Module (600) for Pareto filtering, Delta-ML bandgap calibration, and Quantum ESPRESSO DFT/DFPT execution, and a System Support, Hardware Optimization, and Deployment Module (700) for 3D visualization, data management, active learning retraining, GPU scheduling, and API deployment. The integrated architecture enables automated, accurate, and uncertainty-calibrated crystal material discovery from crystallographic structures.")

    # P54 - P55: Sheet headers with official applicant names
    set_para(54,
             "Applicant(s) Name(s): Dr. VijayKumar K, Matharishwa S, Bichitra Behera, Bharath S, Khushi Kalpesh Joshi       Total number of sheets: 1",
             align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False)

    set_para(55,
             "                                  								           Sheet No: 1",
             align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False)

    # P66: ABSTRACT OF THE INVENTION heading
    set_para(66, "ABSTRACT OF THE INVENTION", align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=True)

    # P67: Abstract text
    set_para(67,
             "The present invention relates to an artificial intelligence based system and computer-implemented method for high-throughput screening of crystalline materials, formation energy prediction, bandgap determination, and quantum mechanical validation using multi-radius periodic graph networks, deep evidential regression, split-conformal calibration, and an automated quantum validation engine. The system receives crystallographic structure files, generates multi-scale periodic graphs across concentric radial cutoffs (4.0 Å, 6.0 Å, 8.0 Å) under periodic boundary conditions to resolve 1-Weisfeiler-Lehman (1-WL) graph isomorphism collisions, and extracts scale-specific representations using parallel edge-conditioned convolutional encoders. A cross-scale attention fusion module adaptively integrates local coordination and extended topological features to produce a unified crystal latent vector. An evidential prediction module parameterizes a continuous Normal-Inverse-Gamma distribution to simultaneously output predicted properties, epistemic model uncertainty, and aleatoric data uncertainty, calibrated via split-conformal prediction to guarantee finite-sample confidence intervals. High-ranking candidates undergo Delta-ML bandgap calibration and automated Quantum ESPRESSO DFT/DFPT electronic and phonon stability verification. The invention achieves state-of-the-art predictive accuracy, resolves 100% of detected database structural collisions, and reduces computational latency by over 99.8%, facilitating deployment across high-performance computing centers and materials discovery laboratories.")

    # P86: We Claim heading
    set_para(86, "We Claim", align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=True)

    # P87 - P93: Claim 1 (System Claim)
    set_para(87, "", align=WD_ALIGN_PARAGRAPH.JUSTIFY, runs_spec=[
        ("A ", False),
        ("computer-implemented system", True),
        (" for high-throughput screening of crystalline materials and property prediction, the system comprising:", False)
    ])

    set_para(88, "", align=WD_ALIGN_PARAGRAPH.JUSTIFY, runs_spec=[
        ("a ", False),
        ("crystal data ingestion and representation module (100)", True),
        (" configured to receive one or more crystallographic structure files and extract atomic coordinates, chemical compositions, fractional coordinate tensors, unit cell lattice matrices, and elemental property feature vectors under periodic boundary conditions;", False)
    ])

    set_para(89, "", align=WD_ALIGN_PARAGRAPH.JUSTIFY, runs_spec=[
        ("a ", False),
        ("multi-scale periodic graph construction module (200)", True),
        (" configured to construct a plurality of concentric periodic interaction graphs corresponding to distinct radial cutoff distances under the minimum image convention, wherein the plurality of concentric cutoff distances decouple local coordination polyhedra from extended network connectivity to resolve 1-Weisfeiler-Lehman (1-WL) graph isomorphism collisions;", False)
    ])

    set_para(90, "", align=WD_ALIGN_PARAGRAPH.JUSTIFY, runs_spec=[
        ("a ", False),
        ("hierarchical graph neural network feature extraction module (300)", True),
        (" comprising parallel edge-conditioned convolutional encoders configured to extract scale-specific invariant latent representations from the constructed multi-scale periodic interaction graphs using continuous radial basis function edge expansions;", False)
    ])

    set_para(91, "", align=WD_ALIGN_PARAGRAPH.JUSTIFY, runs_spec=[
        ("a ", False),
        ("cross-scale attention fusion module (400)", True),
        (" comprising a multi-head attention engine configured to adaptively compute attention weights across the extracted scale-specific invariant representations using a local scale representation as Query and concatenated multi-scale representations as Keys and Values to generate a unified crystal latent vector;", False)
    ])

    set_para(92, "", align=WD_ALIGN_PARAGRAPH.JUSTIFY, runs_spec=[
        ("an ", False),
        ("evidential property prediction and conformal calibration module (500)", True),
        (" configured to parameterize a continuous Normal-Inverse-Gamma distribution from the unified crystal latent vector to output a predicted material property, an epistemic model uncertainty, an aleatoric data uncertainty, and a statistically calibrated confidence interval; and", False)
    ])

    set_para(93, "", align=WD_ALIGN_PARAGRAPH.JUSTIFY, runs_spec=[
        ("a ", False),
        ("multi-tier screening and automated DFT validation module (600)", True),
        (" configured to perform high-throughput thermodynamic Pareto filtering, apply Delta-ML bandgap calibration to correct functional underestimation, and automatically execute ab initio quantum mechanical calculations to verify electronic and vibrational stability.", False)
    ])

    # P94: Claim 2 (Dependent Claim on Claim 1)
    set_para(94, 
             "The system as claimed in claim 1, wherein the multi-scale periodic graph construction module (200) constructs concentric periodic graphs at radial cutoff distances of 4.0 Å, 6.0 Å, and 8.0 Å, and applies Gaussian Radial Basis Functions to expand interatomic distances into continuous edge feature vectors, thereby separating polymorphic structures having identical local one-hop coordination histograms.")

    # P96: Claim 3 (Dependent Claim on Claim 1)
    set_para(96,
             "The system as claimed in claim 1, wherein the evidential property prediction and conformal calibration module (500) outputs Normal-Inverse-Gamma parameters comprising mean gamma, precision v, shape alpha, and scale beta to disentangle epistemic uncertainty from aleatoric uncertainty, and computes non-exchangeable split-conformal prediction intervals guaranteeing valid finite-sample statistical coverage.")

    # P98: Claim 4 (Dependent Claim on Claim 1)
    set_para(98,
             "The system as claimed in claim 1, wherein the multi-tier screening and automated DFT validation module (600) comprises a Tier 2 Delta-ML calibration model trained on paired PBE and HSE06 datasets, and a Tier 3 execution engine configured to automatically generate Quantum ESPRESSO input scripts and execute self-consistent field minimization and phonon dynamical matrix calculations to confirm absence of imaginary vibrational modes.")

    # P100: Claim 5 (Method Claim)
    set_para(100,
             "A computer-implemented method for high-throughput screening of crystalline materials and property prediction, comprising the steps of receiving crystallographic structure data, constructing multi-scale periodic interaction graphs across concentric radial cutoff distances to resolve 1-Weisfeiler-Lehman (1-WL) graph isomorphism collisions, extracting scale-specific latent representations using parallel graph neural network encoders, fusing the scale-specific representations using cross-scale multi-head attention, predicting material properties along with disentangled epistemic and aleatoric uncertainties via Normal-Inverse-Gamma evidential parameterization, calibrating prediction intervals using split-conformal inference, filtering candidates through a multi-tier screening pipeline with Delta-ML bandgap correction, and automatically executing ab initio quantum mechanical simulations to verify thermodynamic and vibrational stability.")

    # Save to original template file AND to dedicated named patent specification file
    doc.save(template_path)
    print(f"Updated {template_path} successfully!")

    doc.save(new_patent_path)
    print(f"Saved dedicated patent document to {new_patent_path} successfully!")

if __name__ == '__main__':
    update_patent_docx()
