
import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="PlaceIQ | Student Career Analytics",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 PlaceIQ")
st.subheader("AI-Based Student Career Readiness & Placement Analytics")
st.caption("Student assessment, placement prediction and personalized career guidance.")

# ==========================================================
# 2. LOAD TRAINED MODEL
# ==========================================================

@st.cache_resource
def load_model():
    model = joblib.load("placeiq_logistic_regression.pkl")
    features = joblib.load("placeiq_feature_names.pkl")
    return model, features

try:
    model, feature_names = load_model()
    model_ready = True
except Exception as e:
    model_ready = False
    st.error(f"Model loading error: {e}")

# ==========================================================
# 3. SESSION STATE
# ==========================================================

for key in ["aptitude_score", "technical_score", "coding_score",
            "placement_probability", "placement_prediction"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ==========================================================
# 4. QUESTION BANKS
# ==========================================================


aptitude_questions = [
    {
        "q": "A product marked at ₹2,500 is sold after successive discounts of 20% and 10%. What is its final selling price?",
        "options": ["₹1,750", "₹1,800", "₹1,850", "₹2,000"],
        "answer": "₹1,800",
        "explanation": "First discount = 2500 × 20/100 = ₹500. Price after first discount = ₹2,000. Second discount = 2000 × 10/100 = ₹200. Final price = ₹1,800."
    },
    {
        "q": "The ratio of A and B's salaries is 3:5. If both salaries increase by ₹10,000, their ratio becomes 5:7. What was their original combined salary?",
        "options": ["₹30,000", "₹35,000", "₹40,000", "₹45,000"],
        "answer": "₹40,000",
        "explanation": "Let the original salaries be 3x and 5x. After adding ₹10,000, the ratio becomes 5:7. Therefore, (3x + 10000)/(5x + 10000) = 5/7. Solving gives x = ₹5,000. Original combined salary = 8x = ₹40,000."
    },
    {
        "q": "A train 180 metres long crosses a pole in 12 seconds. What is its speed in km/h?",
        "options": ["45 km/h", "48 km/h", "54 km/h", "60 km/h"],
        "answer": "54 km/h",
        "explanation": "Speed = Distance / Time = (180 + 0) / 12 = 15 metres/second. Converting into km/h: 15 × 18/5 = 54 km/h."
    },
    {
        "q": "A can complete a job in 12 days and B can complete it in 18 days. How many days will they take working together?",
        "options": ["6.5 days", "7.2 days", "8 days", "9 days"],
        "answer": "7.2 days",
        "explanation": "A's one-day work = 1/12 and B's one-day work = 1/18. Combined work = 1/12 + 1/18 = 5/36. Time taken = 36/5 = 7.2 days."
    },
    {
        "q": "A bag contains 5 red and 3 blue balls. Two balls are drawn randomly without replacement. What is the probability that both are blue?",
        "options": ["1/8", "3/28", "3/14", "1/4"],
        "answer": "3/28",
        "explanation": "Probability of drawing two red balls = (5/8) × (4/7) = 20/56 = 5/14. The correct answer should be 5/14."
    },
    {
        "q": "The average of 8 numbers is 24. If one number, 18, is replaced by 30, what is the new average?",
        "options": ["24.5", "25", "25.5", "26"],
        "answer": "25.5",
        "explanation": "Original total = 8 × 24 = 192. New total = 192 - 18 + 30 = 204. New average = 204/8 = 25.5."
    },
    {
        "q": "What will be the compound interest on ₹10,000 at 10% per annum for 2 years, compounded annually?",
        "options": ["₹2,000", "₹2,050", "₹2,100", "₹2,200"],
        "answer": "₹2,100",
        "explanation": "Principal = ₹10,000, Rate = 10% and Time = 2 years. Using the compound amount formula: A = P(1 + R/100)^T. A = 10000 × (1.10)^2 = ₹12,100. Compound Interest = Amount - Principal = 12100 - 10000 = ₹2,100."
    },
    {
        "q": "A company's revenue increased from ₹240 lakh to ₹300 lakh. What was the percentage increase?",
        "options": ["20%", "22.5%", "25%", "30%"],
        "answer": "25%",
        "explanation": "Original revenue = ₹240 lakh and new revenue = ₹300 lakh. Increase = 300 - 240 = ₹60 lakh. Percentage increase = (Increase/Original value) × 100 = (60/240) × 100 = 25%."
    },
    {
        "q": "Find the next number in the series: 3, 8, 18, 38, 78, ?",
        "options": ["148", "156", "158", "160"],
        "answer": "158",
        "explanation": "The pattern is multiplication by 2 followed by addition of 2. 3 × 2 + 2 = 8; 8 × 2 + 2 = 18; 18 × 2 + 2 = 38; 38 × 2 + 2 = 78. Therefore, the next number = 78 × 2 + 2 = 158."
    },
    {
        "q": "Pipe A fills a tank in 15 hours, while Pipe B empties the full tank in 30 hours. If both are opened together, how long will it take to fill the empty tank?",
        "options": ["20 hours", "25 hours", "30 hours", "45 hours"],
        "answer": "30 hours",
        "explanation": "Pipe A fills 1/15 of the tank per hour. Pipe B empties 1/30 of the tank per hour. Since B empties the tank, subtract its rate from A's rate. Net filling rate = 1/15 - 1/30 = 1/30. Therefore, the tank will be filled in 30 hours."
    }
]



technical_questions = [
    {
        "q": "What is the time complexity of binary search on a sorted array containing n elements?",
        "options": ["O(n)", "O(log n)", "O(n log n)", "O(1)"],
        "answer": "O(log n)",
        "explanation": "Binary search repeatedly divides the search space into half. After each comparison, half of the remaining elements are eliminated. Therefore, the time complexity is O(log n)."
    },
    {
        "q": "Consider the following code. What is its time complexity?\n\nfor i in range(n):\n    j = 1\n    while j < n:\n        j = j * 2",
        "options": ["O(n)", "O(n²)", "O(n log n)", "O(log n)"],
        "answer": "O(n log n)",
        "explanation": "The outer loop executes n times. The inner loop doubles j in every iteration, so it executes approximately log₂(n) times. Total complexity = n × log n = O(n log n)."
    },
    {
        "q": "Which algorithmic growth rate becomes impractical most quickly as input size increases?",
        "options": ["O(n log n)", "O(n²)", "O(2ⁿ)", "O(log n)"],
        "answer": "O(2ⁿ)",
        "explanation": "Exponential complexity grows much faster than polynomial or logarithmic complexity. For every additional input element, the number of operations can approximately double. Therefore, O(2ⁿ) becomes impractical quickly."
    },
    {
        "q": "Which data structure is most suitable for implementing an efficient Least Recently Used (LRU) cache?",
        "options": [
            "Stack and Queue",
            "Hash Map and Doubly Linked List",
            "Binary Search Tree only",
            "Array only"
        ],
        "answer": "Hash Map and Doubly Linked List",
        "explanation": "A Hash Map provides O(1) average-time lookup, while a Doubly Linked List allows O(1) insertion and deletion when a node is known. Together, they support efficient LRU cache operations."
    },
    {
        "q": "What is the time complexity of Breadth-First Search (BFS) in a graph represented using an adjacency list?",
        "options": ["O(V + E)", "O(V²)", "O(E²)", "O(log V)"],
        "answer": "O(V + E)",
        "explanation": "BFS visits each vertex at most once and examines each edge at most once. V represents the number of vertices and E represents the number of edges. Therefore, its complexity is O(V + E)."
    },
    {
        "q": "Which SQL query retrieves the second-highest distinct salary from an Employee table?",
        "options": [
            "SELECT MAX(salary) FROM Employee",
            "SELECT MAX(salary) FROM Employee WHERE salary < (SELECT MAX(salary) FROM Employee)",
            "SELECT MIN(salary) FROM Employee",
            "SELECT salary FROM Employee LIMIT 2"
        ],
        "answer": "SELECT MAX(salary) FROM Employee WHERE salary < (SELECT MAX(salary) FROM Employee)",
        "explanation": "The inner query finds the highest salary. The outer query excludes that salary and selects the maximum among the remaining values, giving the second-highest distinct salary."
    },
    {
        "q": "Which situation can lead to a deadlock in an operating system?",
        "options": [
            "A process continuously executes instructions",
            "Two processes wait indefinitely for resources held by each other",
            "A process completes its execution",
            "The CPU executes multiple instructions"
        ],
        "answer": "Two processes wait indefinitely for resources held by each other",
        "explanation": "A deadlock occurs when processes are permanently blocked because each is waiting for a resource held by another. Circular wait, hold and wait, mutual exclusion, and no preemption are the four necessary conditions."
    },
    {
        "q": "In TCP communication, what is the correct order of the three-way handshake?",
        "options": [
            "ACK → SYN → SYN-ACK",
            "SYN → SYN-ACK → ACK",
            "SYN-ACK → ACK → SYN",
            "ACK → SYN-ACK → SYN"
        ],
        "answer": "SYN → SYN-ACK → ACK",
        "explanation": "The client first sends SYN to request a connection. The server responds with SYN-ACK, and the client sends ACK to complete the connection establishment."
    },
    {
        "q": "A machine learning model performs very well on training data but poorly on unseen test data. What is the most likely problem?",
        "options": ["Underfitting", "Overfitting", "Normalization", "Feature encoding"],
        "answer": "Overfitting",
        "explanation": "Overfitting occurs when a model learns training data too closely, including noise and unnecessary patterns. It achieves high training performance but generalizes poorly to unseen data."
    },
    {
        "q": "Which statement correctly describes the difference between a process and a thread?",
        "options": [
            "Threads have completely separate memory spaces",
            "Processes share all their memory by default",
            "Threads within the same process share memory and resources",
            "A process cannot contain multiple threads"
        ],
        "answer": "Threads within the same process share memory and resources",
        "explanation": "A process has its own address space and resources. Multiple threads within the same process share its memory and resources, but each thread maintains its own stack and execution state."
    }
]



# Language-specific coding questions.
# These are output-prediction and programming logic MCQs.

coding_questions = [
    {
        "q": "What will be the output of the following code?\n\nnums = [1, 2, 3, 4, 5]\nfor i in range(len(nums)):\n    if nums[i] % 2 == 0:\n        nums[i] = nums[i] * 2\nprint(nums)",
        "options": [
            "[1, 2, 3, 4, 5]",
            "[1, 4, 3, 8, 5]",
            "[2, 4, 6, 8, 10]",
            "[1, 2, 6, 4, 10]"
        ],
        "answer": "[1, 4, 3, 8, 5]",
        "explanation": "The loop checks every element. If the element is even, it is multiplied by 2. Therefore, 2 becomes 4 and 4 becomes 8, while odd numbers remain unchanged."
    },
    {
        "q": "What will this function return?\n\ndef calculate(a, b=[]):\n    b.append(a)\n    return b\n\nprint(calculate(1))\nprint(calculate(2))",
        "options": [
            "[1] followed by [2]",
            "[1] followed by [1, 2]",
            "[1, 2] followed by [1, 2]",
            "An error occurs"
        ],
        "answer": "[1] followed by [1, 2]",
        "explanation": "Python evaluates default arguments only once when the function is defined. Therefore, the same list is reused in both function calls. The first call adds 1, and the second call adds 2 to that existing list."
    },
    {
        "q": "What will be the output of this recursive function?\n\ndef mystery(n):\n    if n == 0:\n        return 1\n    return n * mystery(n - 1)\n\nprint(mystery(4))",
        "options": ["10", "16", "24", "120"],
        "answer": "24",
        "explanation": "The function calculates factorial recursively. mystery(4) = 4 × mystery(3), then 3 × 2 × 1 × 1. The final result is 4 × 3 × 2 × 1 = 24."
    },
    {
        "q": "What will be printed by this code?\n\ntext = 'programming'\nfrequency = {}\nfor char in text:\n    frequency[char] = frequency.get(char, 0) + 1\nprint(frequency['g'])",
        "options": ["1", "2", "3", "4"],
        "answer": "2",
        "explanation": "The dictionary stores the frequency of every character. The character 'g' appears twice in the word 'programming', so frequency['g'] returns 2."
    },
    {
        "q": "What will be the output of the following code?\n\nnums = [2, 7, 11, 15]\ntarget = 9\nseen = {}\nfor i, num in enumerate(nums):\n    if target - num in seen:\n        print(seen[target - num], i)\n        break\n    seen[num] = i",
        "options": ["0 1", "1 2", "0 2", "2 3"],
        "answer": "0 1",
        "explanation": "The first element is 2, which is stored in the dictionary with index 0. When the loop reaches 7, the required complement is 9 - 7 = 2. Since 2 is already stored at index 0, the program prints 0 1."
    },
    {
        "q": "What will this function return for the given input?\n\ndef check_palindrome(s):\n    s = s.lower().replace(' ', '')\n    return s == s[::-1]\n\nprint(check_palindrome('Never odd or even'))",
        "options": ["True", "False", "None", "Error"],
        "answer": "True",
        "explanation": "The function converts the string to lowercase and removes spaces. It then compares the processed string with its reverse. 'neveroddoreven' reads the same in both directions, so the result is True."
    },
    {
        "q": "What will be the output of this list comprehension?\n\nmatrix = [[1, 2], [3, 4], [5, 6]]\nresult = [num for row in matrix for num in row if num % 2 == 0]\nprint(result)",
        "options": [
            "[1, 3, 5]",
            "[2, 4, 6]",
            "[[2], [4], [6]]",
            "[1, 2, 3, 4, 5, 6]"
        ],
        "answer": "[2, 4, 6]",
        "explanation": "The first loop selects each row, and the second loop visits each number in that row. The condition retains only even numbers. Therefore, the resulting list is [2, 4, 6]."
    },
    {
        "q": "What will be printed by the following code?\n\ntry:\n    x = 10 / 0\nexcept ZeroDivisionError:\n    print('Error handled')\nfinally:\n    print('Execution completed')",
        "options": [
            "Error handled",
            "Execution completed",
            "Error handled followed by Execution completed",
            "The program stops without printing anything"
        ],
        "answer": "Error handled followed by Execution completed",
        "explanation": "Division by zero raises a ZeroDivisionError. The except block handles the error and prints 'Error handled'. The finally block executes whether an exception occurs or not, so it also prints 'Execution completed'."
    },
    {
        "q": "What will be the output of this object-oriented Python code?\n\nclass A:\n    def show(self):\n        print('Class A')\n\nclass B(A):\n    def show(self):\n        print('Class B')\n\nobj = B()\nobj.show()",
        "options": [
            "Class A",
            "Class B",
            "Class A followed by Class B",
            "Error"
        ],
        "answer": "Class B",
        "explanation": "Class B inherits from Class A but overrides its show() method. When obj.show() is called, Python executes the overridden method in Class B. This demonstrates method overriding."
    },
    {
        "q": "What will be the output of the following code?\n\nnums = [1, 2, 2, 3, 4, 4, 5]\nresult = []\nfor num in nums:\n    if num not in result:\n        result.append(num)\nprint(result)",
        "options": [
            "[1, 2, 2, 3, 4, 4, 5]",
            "[1, 2, 3, 4, 5]",
            "[5, 4, 3, 2, 1]",
            "[1, 3, 5]"
        ],
        "answer": "[1, 2, 3, 4, 5]",
        "explanation": "The program checks whether each number already exists in the result list. It appends only numbers that have not appeared before. This removes duplicates while preserving the original order."
    }
]


# ==========================================================
# 5. REUSABLE ASSESSMENT FUNCTION
# ==========================================================

def show_assessment(title, questions, state_key):

    st.markdown(f"### {title}")
    st.write(f"Total questions: {len(questions)}")
    st.write("Select one answer for each question.")

    with st.form(key=f"{state_key}_form"):

        answers = []

        for i, question in enumerate(questions):

            
            question_parts = question["q"].split("\n\n", 1)

            st.markdown(f"**Q{i + 1}. {question_parts[0]}**")

            if len(question_parts) > 1:
                st.code(question_parts[1], language="python")


            selected = st.radio(
                f"Choose your answer for Q{i + 1}",
                question["options"],
                index=None,
                key=f"{state_key}_{i}"
            )

            answers.append(selected)
            st.divider()

        submitted = st.form_submit_button(
            "Submit Assessment",
            use_container_width=True
        )

    if submitted:

        if any(answer is None for answer in answers):
            st.warning("Please answer all questions before submitting.")

        
        else:
                correct = sum(
                    answers[i] == questions[i]["answer"]
                    for i in range(len(questions))
                )

                score = round((correct / len(questions)) * 100, 2)

                st.session_state[state_key] = score
                st.session_state[f"{state_key}_answers"] = answers.copy()

                st.success("Assessment submitted successfully!")

                col1, col2 = st.columns(2)
                col1.metric("Correct Answers", f"{correct}/{len(questions)}")
                col2.metric("Score", f"{score}%")

                if score >= 80:
                    st.success("Excellent performance!")
                elif score >= 60:
                    st.info("Good effort. Keep improving!")
                else:
                    st.warning("More practice is recommended.")

                st.divider()
                st.subheader("Answer Review & Explanations")

                for i, question in enumerate(questions):
                    st.markdown(f"**Q{i + 1}. {question['q']}**")

                    if answers[i] == question["answer"]:
                        st.success(f"Correct! Your answer: {answers[i]}")
                    else:
                        st.error(f"Your answer: {answers[i]}")

                    st.info(f"Correct answer: {question['answer']}")

                    explanation = question.get(
                        "explanation",
                        "Explanation will be added soon."
                    )
                    st.write(f"**Explanation:** {explanation}")

                    st.divider()

    else:
        st.warning("More practice is recommended.")

# ==========================================================
# 6. APPLICATION NAVIGATION
# ==========================================================

tabs = st.tabs([
    "🏠 Dashboard",
    "👤 Student Profile",
    "🧠 Aptitude",
    "💻 Technical",
    "⌨️ Coding",
    "📊 Career Report"
])

# ==========================================================
# TAB 1 - DASHBOARD
# ==========================================================

with tabs[0]:

    st.header("Welcome to PlaceIQ")

    st.write(
        "PlaceIQ evaluates students through machine learning "
        "and skill-based assessments to help them understand "
        "their placement readiness."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Assessment Modules", "3")
    col2.metric("Supported Coding Languages", "5")
    col3.metric("ML Model", "Logistic Regression")

    st.markdown("### How PlaceIQ works")

    st.markdown("""
    1. Enter your academic and skill information.
    2. Receive an ML-based placement prediction.
    3. Attempt aptitude, technical and coding assessments.
    4. View your scores and career-readiness report.
    5. Identify strengths and areas requiring improvement.
    """)

    if model_ready:
        st.success("Placement prediction model loaded successfully.")
    else:
        st.error("Placement model is not available.")

# ==========================================================
# TAB 2 - STUDENT PROFILE AND PLACEMENT PREDICTION
# ==========================================================

with tabs[1]:

    st.header("Student Profile & Placement Prediction")

    st.info(
        "Enter your details based on your current academic "
        "and skill profile."
    )

    with st.form("student_profile_form"):

        st.subheader("Academic Details")

        col1, col2 = st.columns(2)

    
        with col1:
            cgpa = st.number_input(
                "CGPA (College Academic Performance)",
                4.0, 10.0, 7.5, step=0.1
            )

            ssc = st.number_input(
                "SSC - Secondary School Certificate (Class 10th Marks %)",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )

            hsc = st.number_input(
                "HSC - Higher Secondary Certificate (Class 12th Marks %)",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )

            backlogs = st.number_input(
                "Number of Backlogs",
                0, 3, 0
            )

        with col2:
            internships = st.number_input(
                "Internships", 0, 3, 1
        )

            projects = st.number_input(
            "Projects", 0, 5, 2
        )

            workshops = st.number_input(
            "Workshops / Certifications", 0, 4, 1
        )

            placement_training = st.selectbox(
            "Completed Placement Training?",
            ["Yes", "No"]
        )


        st.subheader("Skill Details")

        col3, col4 = st.columns(2)

        with col3:
            aptitude = st.number_input(
                "Aptitude Score (0-100)",
                20.0, 100.0, 70.0
            )

            technical = st.number_input(
                "Technical Score (0-100)",
                10.0, 100.0, 65.0
            )

            soft_skills = st.number_input(
                "Soft Skills Rating (1-5)",
                1.0, 5.0, 3.5
            )

            communication = st.number_input(
                "Communication Rating (1-5)",
                1.0, 5.0, 3.5
            )

        with col4:
            extracurricular = st.selectbox(
                "Extracurricular Activities",
                ["Yes", "No"]
            )

            mock_interviews = st.number_input(
                "Mock Interviews", 0, 5, 2
            )

            github_repos = st.number_input(
                "GitHub Repositories", 0, 10, 3
            )

            competitive_coding = st.number_input(
                "Competitive Coding Activities", 0, 3, 1
            )

        predict_button = st.form_submit_button(
            "Predict Placement",
            use_container_width=True
        )

    if predict_button:

        if not model_ready:
                st.error("Model could not be loaded.")

        else:

            student_data = {
                "CGPA": cgpa,
                "Internships": internships,
                "Projects": projects,
                "Workshops_Certifications": workshops,
                "AptitudeTestScore": aptitude,
                "SoftSkillsRating": soft_skills,
                "ExtracurricularActivities": (
                    1 if extracurricular == "Yes" else 0
                ),
                "PlacementTraining": (
                    1 if placement_training == "Yes" else 0
                ),
                "SSC_Marks": ssc,
                "HSC_Marks": hsc,
                "Backlogs": backlogs,
                "CommunicationScore": communication,
                "TechnicalScore": technical,
                "MockInterviews": mock_interviews,
                "GitHub_Repos": github_repos,
                "CompetitiveCoding": competitive_coding
            }

            input_df = pd.DataFrame(
                [student_data],
                columns=feature_names
            )
            st.write("DEBUG - CGPA sent to model:", input_df["CGPA"].iloc[0])

            prediction = model.predict(input_df)[0]

            probabilities = model.predict_proba(input_df)[0]

            placed_index = list(model.classes_).index(1)

            probability = probabilities[placed_index] * 100

            st.session_state.placement_probability = round(
                probability, 2
            )

            st.session_state.placement_prediction = int(prediction)

            st.markdown("### Placement Prediction Result")

            st.metric(
                "Estimated Placement Probability",
                f"{probability:.2f}%"
            )

            if prediction == 1:
                st.success(
                    "The model predicts: Placed"
                )
            else:
                st.warning(
                    "The model predicts: Not Placed"
                )

            st.caption(
                "This is a model estimate based on a synthetic "
                "dataset, not a guarantee of actual placement."
            )

# ==========================================================
# TAB 3 - APTITUDE ASSESSMENT
# ==========================================================

with tabs[2]:

    st.header("Aptitude Assessment")

    st.write(
        "This assessment evaluates basic quantitative aptitude "
        "and logical reasoning."
    )

    show_assessment(
        "Aptitude Test",
        aptitude_questions,
        "aptitude_score"
    )

# ==========================================================
# TAB 4 - TECHNICAL ASSESSMENT
# ==========================================================

with tabs[3]:

    st.header("Technical Assessment")

    st.write(
        "This assessment evaluates fundamental knowledge "
        "of programming, databases and machine learning."
    )

    show_assessment(
        "Technical Test",
        technical_questions,
        "technical_score"
    )

# ==========================================================
# TAB 5 - CODING ASSESSMENT
# ==========================================================

with tabs[4]:

    
    st.header("Coding Assessment")

    st.write(
        "Test your programming knowledge through Python-based "
        "coding problems, output prediction, debugging and logical reasoning."
    )

    show_assessment(
        "Coding Assessment",
        coding_questions,
        "coding_score"
    )


# ==========================================================
# TAB 6 - CAREER READINESS REPORT
# ==========================================================

with tabs[5]:

    st.header("Student Career Readiness Report")

    st.write(
        "Your report combines the results of your completed "
        "assessments and your placement prediction."
    )

    scores = {
        "Aptitude": st.session_state.aptitude_score,
        "Technical": st.session_state.technical_score,
        "Coding": st.session_state.coding_score
    }

    completed = [
        score for score in scores.values()
        if score is not None
    ]

    st.subheader("Assessment Results")

    for name, score in scores.items():

        if score is None:
            st.warning(f"{name}: Not completed yet.")
        else:
            st.metric(f"{name} Score", f"{score}%")

    if len(completed) == 3:

        readiness = round(sum(completed) / 3, 2)

        st.divider()

        st.subheader("Assessment-Based Career Readiness")

        st.metric(
            "Assessment-Based Readiness Score",
            f"{readiness}%"
        )

        st.progress(readiness / 100)

        if readiness >= 80:
            st.success(
                "Strong assessment performance. "
                "Continue practising to maintain your skills."
            )
        elif readiness >= 60:
            st.info(
                "Moderate assessment performance. "
                "Focus on improving weaker areas."
            )
        else:
            st.warning(
                "More preparation is recommended "
                "before placement assessments."
            )

        st.subheader("Personalized Improvement Suggestions")

        for name, score in scores.items():

            if score < 60:
                st.error(
                    f"{name}: Needs improvement. "
                    "Practise regularly and attempt more questions."
                )

            elif score < 80:
                st.info(
                    f"{name}: Good foundation. "
                    "Work on accuracy and consistency."
                )

            else:
                st.success(
                    f"{name}: Strong performance. "
                    "Continue advanced-level practice."
                )

    else:
        st.info(
            "Complete all three assessments to generate "
            "your overall readiness score."
        )

    if st.session_state.placement_probability is not None:

        st.divider()

        st.subheader("ML Placement Prediction")

        st.metric(
            "Estimated Placement Probability",
            f"{st.session_state.placement_probability}%"
        )

        status = (
            "Placed"
            if st.session_state.placement_prediction == 1
            else "Not Placed"
        )

        st.write(f"Model prediction: **{status}**")

        st.caption(
            "Placement prediction and assessment-based readiness "
            "are separate results. The assessment score is not "
            "used as an input to the trained ML model."
        )
        if len(completed) == 3:
                st.divider()
                st.subheader("Combined Career Analysis")

                st.write(
                    f"Your assessment-based readiness score is "
                    f"{readiness}%, while your ML-estimated "
                    f"placement probability is "
                    f"{st.session_state.placement_probability}%."
                )

                if readiness >= 70 and st.session_state.placement_probability >= 70:
                    st.success(
                        "Your assessment performance and ML prediction "
                        "both indicate encouraging results. Continue "
                        "developing your skills and preparing for placements."
                    )

                elif readiness < 70 and st.session_state.placement_probability >= 70:
                    st.warning(
                        "Your ML prediction is encouraging, but your "
                        "assessment performance indicates areas that "
                        "need improvement. Focus on aptitude, technical "
                        "knowledge and coding practice."
                    )

                elif readiness >= 70 and st.session_state.placement_probability < 70:
                    st.info(
                        "Your assessment performance is encouraging, "
                        "but the ML model gives a lower placement estimate. "
                        "Review your academic profile and practical skills."
                    )

                else:
                    st.warning(
                        "Both results indicate that further preparation "
                        "may be beneficial. Work on your weaker skills "
                        "and strengthen your academic and practical profile."
                    )

    else:
        st.info(
            "Complete your student profile to view the "
            "ML-based placement prediction."
        )

st.divider()

st.caption(
    "PlaceIQ | Student Career Readiness and Placement Analytics "
    "| Academic Project"
)
