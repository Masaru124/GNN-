import docx
from docx.shared import Pt

def update_patent_applicant_details():
    src_path = 'Applicant details for utility Patent (completed).docx'
    
    applicants = [
        {
            "sno": "1",
            "name": "Dr. VijayKumar K",
            "designation": "Professor & HOD",
            "email": "kmk.vijay@gmail.com",
            "mobile": "+91 98425 41006 (Primary Contact)",
            "address": "Department of Computer Science and Engineering (Data Science), AMC Engineering College, Bannerghatta Main Road, Kalkere, Bengaluru",
            "state": "Karnataka",
            "country": "India",
            "pin": "560083"
        },
        {
            "sno": "2",
            "name": "Mr. Matharishwa S",
            "designation": "Student",
            "email": "anithamatharisw110@gmail.com",
            "mobile": "+91 84313 89153",
            "address": "Department of Computer Science and Engineering (Data Science), AMC Engineering College, Bannerghatta Main Road, Kalkere, Bengaluru",
            "state": "Karnataka",
            "country": "India",
            "pin": "560083"
        },
        {
            "sno": "3",
            "name": "Mr. Bichitra Behera",
            "designation": "Student",
            "email": "bichitrabehera.345@gmail.com",
            "mobile": "+91 70197 34878",
            "address": "Department of Computer Science and Engineering (Data Science), AMC Engineering College, Bannerghatta Main Road, Kalkere, Bengaluru",
            "state": "Karnataka",
            "country": "India",
            "pin": "560083"
        },
        {
            "sno": "4",
            "name": "Mr. Bharath S",
            "designation": "Student",
            "email": "bharath248m@gmail.com",
            "mobile": "+91 8073 950 845",
            "address": "Department of Computer Science and Engineering (Data Science), AMC Engineering College, Bannerghatta Main Road, Kalkere, Bengaluru",
            "state": "Karnataka",
            "country": "India",
            "pin": "560083"
        },
        {
            "sno": "5",
            "name": "Ms. Khushi Kalpesh Joshi",
            "designation": "Student",
            "email": "Khushijoshi.amcec@gmail.com",
            "mobile": "+91 88841 56247",
            "address": "Department of Computer Science and Engineering (Data Science), AMC Engineering College, Bannerghatta Main Road, Kalkere, Bengaluru",
            "state": "Karnataka",
            "country": "India",
            "pin": "560083"
        }
    ]

    doc = docx.Document(src_path)

    # 1. Title in Paragraph 0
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

    # 2. Table 0: Applicant Details
    t0 = doc.tables[0]
    while len(t0.rows) > 6:
        t0._element.remove(t0.rows[-1]._element)

    for i, app in enumerate(applicants):
        row = t0.rows[i + 1]
        
        # S.No
        c0 = row.cells[0]
        c0.text = ""
        r = c0.paragraphs[0].add_run(app["sno"])
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10)

        # Name
        c1 = row.cells[1]
        c1.text = ""
        r = c1.paragraphs[0].add_run(app["name"])
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10)

        # Nationality
        c2 = row.cells[2]
        c2.text = ""
        r = c2.paragraphs[0].add_run("Indian")
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10)

        # Address & Contact
        c3 = row.cells[3]
        c3.text = ""
        full_addr = f"{app['designation']}, {app['address']}, {app['state']} {app['pin']} Email: {app['email']} Mobile: {app['mobile']}"
        r = c3.paragraphs[0].add_run(full_addr)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10)

        # Signature
        c4 = row.cells[4]
        c4.text = ""

    # 3. Table 1: Address For Service
    t1 = doc.tables[1]
    while len(t1.rows) > 1:
        t1._element.remove(t1.rows[-1]._element)

    col_widths = [3957320, 2610485, 2250440]

    def add_field(p, label, val):
        r1 = p.add_run(label)
        r1.bold = True
        r1.font.name = 'Times New Roman'
        r1.font.size = Pt(10)
        
        r2 = p.add_run(val)
        r2.bold = False
        r2.font.name = 'Times New Roman'
        r2.font.size = Pt(10)

    for app in applicants:
        row = t1.add_row()
        for c_idx, width in enumerate(col_widths):
            row.cells[c_idx].width = width

        # Col 0: Address
        c0 = row.cells[0]
        c0.text = ""
        p = c0.paragraphs[0]
        add_field(p, "Name: ", f"{app['name']} ({app['designation']})")
        
        p = c0.add_paragraph()
        add_field(p, "Address: ", app["address"])
        
        p = c0.add_paragraph()
        add_field(p, "State: ", app["state"])
        
        p = c0.add_paragraph()
        add_field(p, "Country: ", app["country"])
        
        p = c0.add_paragraph()
        add_field(p, "PIN: ", app["pin"])

        # Col 1: Email
        c1 = row.cells[1]
        c1.text = ""
        r1 = c1.paragraphs[0].add_run(app["email"])
        r1.font.name = 'Times New Roman'
        r1.font.size = Pt(10)

        # Col 2: Mobile Number
        c2 = row.cells[2]
        c2.text = ""
        r2 = c2.paragraphs[0].add_run(app["mobile"])
        r2.font.name = 'Times New Roman'
        r2.font.size = Pt(10)

    # Save to completed copy
    doc.save('Applicant details for utility Patent (completed).docx')
    print("Saved 'Applicant details for utility Patent (completed).docx' successfully!")

    # Attempt saving to original file name
    orig_path = 'Applicant details for utility Patent (1).docx'
    try:
        doc.save(orig_path)
        print(f"Saved '{orig_path}' successfully!")
    except PermissionError:
        print(f"Notice: '{orig_path}' is currently open in Word. Please close Word and we can re-save, or use 'Applicant details for utility Patent (completed).docx'.")

if __name__ == '__main__':
    update_patent_applicant_details()
