
import streamlit as st
import pandas as pd
import joblib
import os

from ai_questions import (
    SUPPORTED_ASSESSMENTS,
    safe_generate_questions,
)
from coding_arena import render_coding_arena

# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="PlaceIQ | Student Career Analytics",
    page_icon="🎓",
    layout="wide"
)

# ==========================================================
# PLACEIQ VISUAL SYSTEM - VERSION 2
# ==========================================================
st.markdown("""
<style>
:root {
    --pq-bg: #0B1220;
    --pq-panel: #131F33;
    --pq-panel-2: #182840;
    --pq-accent: #5EEAD4;
    --pq-text: #F1F5F9;
    --pq-muted: #9FB0C5;
}
.stApp { background: var(--pq-bg); color: var(--pq-text); }
.block-container { padding-top: 1.7rem; padding-bottom: 2.5rem; max-width: 1440px; }
[data-testid="stHeader"] { background: rgba(11,18,32,0.85); }
[data-testid="stSidebar"] { background: #0E192B; border-right: 1px solid #24354D; }
h1, h2, h3 { letter-spacing: -0.025em; }
h1 { font-weight: 800; }
p, label, .stMarkdown { color: var(--pq-text); }
small, [data-testid="stCaptionContainer"] { color: var(--pq-muted) !important; }
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #17263D, #111D30);
    border: 1px solid #263B56;
    padding: 17px 18px;
    border-radius: 15px;
}
[data-testid="stMetricLabel"] { color: #AFC0D4 !important; }
[data-testid="stMetricValue"] { color: #F8FAFC !important; font-weight: 750; }
.stTabs [data-baseweb="tab-list"] {
    gap: 8px; background: #101C2E; padding: 8px;
    border: 1px solid #24354D; border-radius: 14px;
}
.stTabs [data-baseweb="tab"] {
    height: 44px; border-radius: 10px; padding: 0 16px;
    color: #B8C7D9; background: transparent;
}
.stTabs [aria-selected="true"] {
    background: #1B3549 !important; color: var(--pq-accent) !important;
}
.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(90deg, #0F766E, #0D9488);
    color: white; border: 0; border-radius: 10px;
    font-weight: 650; min-height: 2.7rem;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    border: 1px solid var(--pq-accent); color: white;
}
div[data-testid="stForm"] {
    background: #101D30; border: 1px solid #263B56;
    border-radius: 16px; padding: 22px;
}
.stRadio > div { gap: 8px; }
.stRadio label {
    background: #14243A; border: 1px solid #2A405B;
    border-radius: 10px; padding: 8px 12px; margin-bottom: 4px;
}
.stProgress > div > div > div > div { background: var(--pq-accent); }
hr { border-color: #263B56; }
[data-testid="stAlert"] { border-radius: 12px; }
.pq-hero {
    background: linear-gradient(115deg, #142A40 0%, #102235 58%, #123B42 100%);
    border: 1px solid #2A5260; border-radius: 20px;
    padding: 25px 28px; margin: 5px 0 22px 0;
}
.pq-kicker { color: #5EEAD4; text-transform: uppercase; letter-spacing: .14em;
    font-size: .72rem; font-weight: 800; }
.pq-title { color: #F8FAFC; font-size: 2.1rem; font-weight: 850;
    line-height: 1.15; margin: 7px 0; }
.pq-subtitle { color: #C1D0DF; font-size: 1rem; margin: 0; }
.pq-section {
    color: #5EEAD4; font-size: .76rem; text-transform: uppercase;
    letter-spacing: .12em; font-weight: 800; margin-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="pq-hero">
  <div class="pq-kicker">Student intelligence platform</div>
  <div class="pq-title">🎓 PlaceIQ</div>
  <p class="pq-subtitle">AI-Based Student Career Readiness &amp; Placement Analytics</p>
  <p class="pq-subtitle">Assess skills · Understand readiness · Make informed placement-preparation decisions</p>
</div>
""", unsafe_allow_html=True)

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
        "explanation": "There are 3 blue balls out of 8 initially. After drawing one blue ball, 2 blue balls remain out of 7. Probability = (3/8) × (2/7) = 6/56 = 3/28."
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

    elif st.session_state.get(state_key) is None:
        st.info("Complete the questions and submit your assessment to see your score.")


# ==========================================================
# AI-GENERATED ASSESSMENT RENDERER
# ==========================================================

def render_ai_assessment(assessment_type):
    """
    Render a Gemini-powered aptitude or technical assessment.
    Scores are saved into the existing session-state keys
    consumed by the Career Readiness Report.
    """

    config = SUPPORTED_ASSESSMENTS[assessment_type]
    prefix = f"ai_{assessment_type}"
    score_key = f"{assessment_type}_score"

    questions_key = f"{prefix}_questions"
    submitted_key = f"{prefix}_submitted"
    generation_key = f"{prefix}_generation"

    if questions_key not in st.session_state:
        st.session_state[questions_key] = None

    if submitted_key not in st.session_state:
        st.session_state[submitted_key] = False

    if generation_key not in st.session_state:
        st.session_state[generation_key] = 0

    st.markdown("### Configure Your Assessment")

    # Keep the two main assessment settings aligned in one row.
    col1, col2 = st.columns(2)

    with col1:
        difficulty = st.selectbox(
            "Difficulty Level",
            ["Medium", "Hard", "Mixed", "Easy"],
            index=0,
            key=f"{prefix}_difficulty"
        )

    with col2:
        question_count = st.selectbox(
            "Number of Questions",
            [5, 10],
            index=1,
            key=f"{prefix}_count"
        )

    # Optional generation setting gets its own full-width row.
    with st.container(border=True):
        st.markdown("**Question Generation**")
        force_refresh = st.checkbox(
            "Generate fresh questions",
            value=False,
            key=f"{prefix}_force_refresh",
            help="Bypasses the local cache and makes a new Gemini API request."
        )
        st.caption(
            "Optional: turn this on to request a new question set instead of "
            "reusing questions already saved in the local cache."
        )

    selected_topics = st.multiselect(
        "Select Assessment Topics",
        options=config["topics"],
        default=config["topics"][:3],
        key=f"{prefix}_topics"
    )

    st.caption(
        "Gemini-generated questions are cached locally. "
        "If Gemini is unavailable, PlaceIQ uses its local fallback bank. "
        "Fallback questions may not cover every selected topic."
    )

    if st.button(
        "Generate AI Assessment",
        key=f"{prefix}_generate",
        use_container_width=True
    ):
        if not selected_topics:
            st.warning("Please select at least one assessment topic.")
        else:
            with st.spinner("Preparing your assessment..."):
                generated_questions = safe_generate_questions(
                    assessment_type=assessment_type,
                    question_count=question_count,
                    difficulty=difficulty,
                    topics=selected_topics,
                    force_refresh=force_refresh
                )

            if generated_questions:
                st.session_state[questions_key] = generated_questions
                st.session_state[submitted_key] = False
                st.session_state[generation_key] += 1
                st.session_state[score_key] = None
                st.session_state[f"{prefix}_answers"] = []
                st.rerun()

    questions = st.session_state.get(questions_key)

    if not questions:
        st.info("Choose your preferences and generate an assessment to begin.")
        return

    st.divider()
    st.markdown("### Your Assessment")
    st.write(f"Questions available: **{len(questions)}**")

    if len(questions) < question_count:
        st.info(
            f"Only {len(questions)} questions are currently available "
            "for this fallback difficulty level."
        )

    generation = st.session_state[generation_key]
    form_key = f"{prefix}_assessment_form_{generation}"

    with st.form(key=form_key):
        selected_answers = []

        for index, question in enumerate(questions):
            st.markdown(f"**Q{index + 1}. {question['question']}**")

            selected_answer = st.radio(
                f"Select your answer for question {index + 1}",
                options=question["options"],
                index=None,
                key=f"{prefix}_answer_{generation}_{index}",
                label_visibility="collapsed"
            )
            selected_answers.append(selected_answer)
            st.divider()

        submitted = st.form_submit_button(
            "Submit Assessment",
            use_container_width=True
        )

    if submitted:
        if any(answer is None for answer in selected_answers):
            st.warning("Please answer every question before submitting.")
        else:
            correct_count = sum(
                selected_answers[index] == question["correct_answer"]
                for index, question in enumerate(questions)
            )
            score = round((correct_count / len(questions)) * 100, 2)

            st.session_state[score_key] = score
            st.session_state[f"{prefix}_answers"] = selected_answers.copy()
            st.session_state[submitted_key] = True
            st.rerun()

    if st.session_state.get(submitted_key):
        answers = st.session_state.get(f"{prefix}_answers", [])
        score = st.session_state.get(score_key)

        if score is not None and len(answers) == len(questions):
            correct_count = sum(
                answers[index] == question["correct_answer"]
                for index, question in enumerate(questions)
            )

            st.divider()
            st.subheader("Assessment Result")

            result_col1, result_col2 = st.columns(2)
            result_col1.metric(
                "Correct Answers",
                f"{correct_count}/{len(questions)}"
            )
            result_col2.metric("Your Score", f"{score}%")

            st.progress(score / 100)

            if score >= 80:
                st.success("Excellent performance! Keep practising at this level.")
            elif score >= 60:
                st.info("Good effort. Review the explanations and strengthen weaker topics.")
            else:
                st.warning("More practice is recommended. Focus on the explanations below.")

            st.subheader("Answer Review and Explanations")

            for index, question in enumerate(questions):
                st.markdown(f"**Q{index + 1}. {question['question']}**")

                if answers[index] == question["correct_answer"]:
                    st.success(f"Your answer: {answers[index]} — Correct")
                else:
                    st.error(f"Your answer: {answers[index]} — Incorrect")

                st.info(f"Correct answer: {question['correct_answer']}")
                st.write(f"**Topic:** {question.get('topic', 'General')}")
                st.write(
                    f"**Difficulty:** {question.get('difficulty', 'Not specified')}"
                )
                st.write(
                    f"**Explanation:** {question.get('explanation', 'No explanation available.')}"
                )
                st.divider()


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

    st.markdown('<div class="pq-section">Overview</div>', unsafe_allow_html=True)
    st.header("Your career readiness workspace")

    st.write(
        "PlaceIQ combines skill-based assessments, practical coding challenges "
        "and student-profile analysis to help students understand their "
        "career readiness."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Assessment Modules", "3")
        st.caption("Aptitude · Technical · Coding")

    with col2:
        st.metric("Coding Arena", "4 Languages")
        st.caption("C · C++ · Java · Python")

    with col3:
        st.metric("Placement Prediction", "Personalized")
        st.caption("Based on student profile information")

    st.divider()
    st.markdown("### How PlaceIQ works")

    st.markdown("""
    1. **Build your student profile** — enter academic details and skill-related information.
    2. **Receive a placement estimate** based on your student profile.
    3. **Practise with AI-generated assessments** in aptitude and technical subjects.
    4. **Demonstrate coding skills** by solving programming problems in C, C++, Java or Python.
    5. **Review your career report** to understand your performance and identify areas for improvement.
    """)

    if model_ready:
        st.success("Placement prediction is ready to use.")
    else:
        st.error("Placement prediction is currently unavailable.")

    st.caption(
        "PlaceIQ is an academic project. Placement estimates are model-based "
        "indicators and are not guarantees of actual placement."
    )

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
                "This is an academic model estimate based on synthetic "
                "dataset, not a guarantee of actual placement."
            )

# ==========================================================
# TAB 3 - APTITUDE ASSESSMENT
# ==========================================================

with tabs[2]:

    st.header("AI-Powered Aptitude Assessment")

    st.write(
        "Assess quantitative aptitude, numerical ability and logical "
        "reasoning using dynamically generated placement-style questions."
    )

    render_ai_assessment("aptitude")

# ==========================================================
# TAB 4 - TECHNICAL ASSESSMENT
# ==========================================================

with tabs[3]:

    st.header("AI-Powered Technical Assessment")

    st.write(
        "Evaluate programming, SQL, DBMS, data structures, algorithms "
        "and computer science fundamentals through placement-oriented questions."
    )

    render_ai_assessment("technical")

# ==========================================================
# TAB 5 - CODING ASSESSMENT
# ==========================================================

with tabs[4]:
    render_coding_arena()


# ==========================================================
# TAB 6 - CAREER READINESS REPORT
# ==========================================================

with tabs[5]:

    st.header("Student Career Readiness Report")

    st.write(
        "Your report combines the results of your completed "
        "assessments and your placement prediction."
    )

    coding_problem_results = st.session_state.get("coding_problem_results", {})
    coding_completed_count = sum(
        1 for problem_name in ["Two Sum (Array + Hash Map)",
                               "Valid Palindrome (Strings + Two Pointers)"]
        if problem_name in coding_problem_results
    )
    coding_total_problems = 2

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

        if name == "Coding" and score is None:
            if coding_completed_count > 0:
                st.warning(
                    f"Coding: In progress — {coding_completed_count}/"
                    f"{coding_total_problems} problems completed. "
                    "Complete both problems to receive the final coding score."
                )
            else:
                st.warning("Coding: Not completed yet. Complete both coding problems.")
        elif score is None:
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
