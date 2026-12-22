import os
import shutil
import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

def fill_applicant_details():
    doc_path = 'Applicant details for utility Patent (1).docx'
    backup_path = 'Applicant details for utility Patent (1)_backup.docx'
    
    if not os.path.exists(backup_path):
        shutil.copyfile(doc_path, backup_path)
        print(f"Backed up to {backup_path}")

    doc = docx.Document(doc_path)

    # 1. Update Title of the Invention in Paragraph 0
    # Official Patent Title (strictly distinct from the academic research paper)
    patent_title = "An Artificial Intelligence Based System and Method for High-Throughput Screening of Crystalline Materials Using Multi-Radius Periodic Graph Networks and Calibrated Uncertainty Estimation"
    
    p0 = doc.paragraphs[0]
    p0.text = ""
    r_label = p0.add_run("Title of the Invention:  ")
    r_label.bold = True
    r_label.font.name = 'Times New Roman'
    r_label.font.size = Pt(11)
    
    r_title = p0.add_run(patent_title)
    r_title.bold = False
    r_title.font.name = 'Times New Roman'
    r_title.font.size = Pt(11)

    # 2. Update Table 0 (Applicant Details)
    t0 = doc.tables[0]

    # Applicants data list
    applicants = [
        {
            "sno": "1",
            "name": "Dr. VijayKumar K (Professor & HOD)",
            "nationality": "Indian",
            "address": "Professor & HOD, Department of Computer Science and Engineering (Data Science), AMC Engineering College, Bannerghatta Main Road, Kalkere, Bengaluru, Karnataka 560083 kmk.vijay@gmail.com"
        },
        {
            "sno": "2",
            "name": "Mr. Matharishwa S",
            "nationality": "Indian",
            "address": "Student, Department of Computer Science and Engineering (Data Science), AMC Engineering College, Bannerghatta Main Road, Kalkere, Bengaluru, Karnataka 560083 anithamatharisw110@gmail.com"
        },
        {
            "sno": "3",
            "name": "Mr. Bichitra Behera",
            "nationality": "Indian",
            "address": "Student, Department of Computer Science and Engineering (Data Science), AMC Engineering College, Bannerghatta Main Road, Kalkere, Bengaluru, Karnataka 560083 bichitrabehera.345@gmail.com"
        },
        {
            "sno": "4",
            "name": "Mr. Bharath S",
            "nationality": "Indian",
            "address": "Student, Department of Computer Science and Engineering (Data Science), AMC Engineering College, Bannerghatta Main Road, Kalkere, Bengaluru, Karnataka 560083 bharath248m@gmail.com"
        },
        {
            "sno": "5",
            "name": "Ms. Khushi Kalpesh Joshi",
            "nationality": "Indian",
            "address": "Student, Department of Computer Science and Engineering (Data Science), AMC Engineering College, Bannerghatta Main Road, Kalkere, Bengaluru, Karnataka 560083 Khushijoshi.amcec@gmail.com"
        }
    ]

    # Populate rows 1 to 5
    for i, app in enumerate(applicants):
        row = t0.rows[i + 1] # Row 0 is header
        
        # Col 0: S. No.
        c0 = row.cells[0]
        c0.text = ""
        r = c0.paragraphs[0].add_run(app["sno"])
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10)

        # Col 1: Name
        c1 = row.cells[1]
        c1.text = ""
        r = c1.paragraphs[0].add_run(app["name"])
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10)

        # Col 2: Nationality
        c2 = row.cells[2]
        c2.text = ""
        r = c2.paragraphs[0].add_run(app["nationality"])
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10)

        # Col 3: Address
        c3 = row.cells[3]
        c3.text = ""
        r = c3.paragraphs[0].add_run(app["address"])
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10)

        # Col 4: Signature (leave blank for physical/digital sign)
        c4 = row.cells[4]
        c4.text = ""

    # Remove extra rows (rows 6 and 7 if present)
    while len(t0.rows) > 6:
        extra_row = t0.rows[-1]
        t0._element.remove(extra_row._element)
    print(f"Table 0 now has {len(t0.rows)} rows (1 header + 5 applicants).")

    # 3. Update Table 1 (Address For service)
    t1 = doc.tables[1]
    row1 = t1.rows[1]

    # Cell 0: Address breakdown
    c_addr = row1.cells[0]
    c_addr.text = ""
    
    def add_field(p, label, val):
        r1 = p.add_run(label)
        r1.bold = True
        r1.font.name = 'Times New Roman'
        r1.font.size = Pt(10)
        
        r2 = p.add_run(val)
        r2.bold = False
        r2.font.name = 'Times New Roman'
        r2.font.size = Pt(10)

    p = c_addr.paragraphs[0]
    add_field(p, "Name: ", "Dr. VijayKumar K (Professor & HOD)")
    
    p = c_addr.add_paragraph()
    add_field(p, "Address: ", "Department of Computer Science and Engineering (Data Science), AMC Engineering College, Bannerghatta Main Road, Kalkere, Bengaluru")
    
    p = c_addr.add_paragraph()
    add_field(p, "State: ", "Karnataka")
    
    p = c_addr.add_paragraph()
    add_field(p, "Country: ", "India")
    
    p = c_addr.add_paragraph()
    add_field(p, "PIN: ", "560083")

    # Cell 1: Email
    c_email = row1.cells[1]
    c_email.text = ""
    p_email = c_email.paragraphs[0]
    r_email = p_email.add_run("kmk.vijay@gmail.com")
    r_email.font.name = 'Times New Roman'
    r_email.font.size = Pt(10)

    # Cell 2: Mobile Number
    c_mob = row1.cells[2]
    c_mob.text = ""
    p_mob = c_mob.paragraphs[0]
    r_mob = p_mob.add_run("+91-XXXXXXXXXX (Primary Contact)")
    r_mob.font.name = 'Times New Roman'
    r_mob.font.size = Pt(10)

    # Save document
    doc.save(doc_path)
    print(f"Successfully updated {doc_path}!")

if __name__ == '__main__':
    fill_applicant_details()
