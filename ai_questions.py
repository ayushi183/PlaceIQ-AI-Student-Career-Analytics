"""
PlaceIQ - Generative AI Assessment Engine
----------------------------------------
This module dynamically generates MCQ assessments
using the Gemini API.

Supported assessment types:
    1. Aptitude
    2. Technical

Features:
    - Structured JSON generation
    - Question validation
    - Option validation
    - Correct-answer validation
    - Duplicate-question checks
    - Retry handling
    - API error handling
    - Difficulty-level control
    - Topic customization
"""

import json
import random
import re
import time
import hashlib
from pathlib import Path

import streamlit as st
from google import genai


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_NAME = "gemini-3.8-flash"

DEFAULT_QUESTION_COUNT = 10

SUPPORTED_ASSESSMENTS = {
    "aptitude": {
        "name": "Aptitude",
        "topics": [
            "Quantitative Aptitude",
            "Logical Reasoning",
            "Numerical Ability",
            "Percentage",
            "Profit and Loss",
            "Ratio and Proportion",
            "Time and Work",
            "Time and Distance",
            "Number Series",
            "Probability",
            "Basic Data Interpretation",
        ],
    },
    "technical": {
        "name": "Technical",
        "topics": [
            "Python Programming",
            "SQL",
            "DBMS",
            "Data Structures",
            "Algorithms",
            "OOP",
            "Operating Systems",
            "Computer Networks",
            "Software Engineering",
            "Basic Computer Science",
        ],
    },
}


# ==========================================================
# QUESTION RESPONSE SCHEMA
# ==========================================================

QUESTION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "questions": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "question": {
                        "type": "STRING"
                    },
                    "options": {
                        "type": "ARRAY",
                        "items": {
                            "type": "STRING"
                        }
                    },
                    "correct_answer": {
                        "type": "STRING"
                    },
                    "explanation": {
                        "type": "STRING"
                    },
                    "topic": {
                        "type": "STRING"
                    },
                    "difficulty": {
                        "type": "STRING"
                    },
                },
                "required": [
                    "question",
                    "options",
                    "correct_answer",
                    "explanation",
                    "topic",
                    "difficulty",
                ],
            },
        }
    },
    "required": ["questions"],
}


# ==========================================================
# API CLIENT
# ==========================================================

def get_gemini_client():
    """
    Creates a Gemini API client using Streamlit secrets.

    The API key is never hardcoded in this file.
    """

    try:
        api_key = st.secrets.get("GEMINI_API_KEY", None)

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing from "
                ".streamlit/secrets.toml"
            )

        client = genai.Client(api_key=api_key)

        return client

    except Exception as error:
        raise RuntimeError(
            f"Unable to initialize Gemini client: {error}"
        ) from error


# ==========================================================
# PROMPT BUILDER
# ==========================================================

def build_prompt(
    assessment_type,
    question_count=10,
    difficulty="Mixed",
    topics=None,
):
    """
    Builds a detailed prompt for generating questions.

    Parameters:
        assessment_type: aptitude or technical
        question_count: number of questions
        difficulty: Easy, Medium, Hard or Mixed
        topics: optional topic list

    Returns:
        A structured prompt string.
    """

    assessment_type = assessment_type.lower().strip()

    if assessment_type not in SUPPORTED_ASSESSMENTS:
        raise ValueError(
            "Unsupported assessment type."
        )

    assessment_name = (
        SUPPORTED_ASSESSMENTS[assessment_type]["name"]
    )

    if topics is None:
        topics = (
            SUPPORTED_ASSESSMENTS[
                assessment_type
            ]["topics"]
        )

    topics_text = ", ".join(topics)

    prompt = f"""
You are an expert placement assessment designer.

Generate {question_count} unique multiple-choice questions
for a student placement readiness assessment.

ASSESSMENT TYPE:
{assessment_name}

DIFFICULTY:
{difficulty}

ALLOWED TOPICS:
{topics_text}

REQUIREMENTS:

1. Generate exactly {question_count} questions.

2. Every question must have exactly four answer options.

3. Only one option must be correct.

4. The correct_answer field must contain the exact
   text of one of the four options.

5. Questions must be clear and grammatically correct.

6. Avoid duplicate questions.

7. Avoid ambiguous questions.

8. Do not create questions with multiple correct answers.

9. Questions should be appropriate for university
   students preparing for placements.

10. Include a detailed but concise explanation of
    why the correct answer is correct.

11. Each question must have a topic.

12. Each question must have a difficulty value:
    Easy, Medium or Hard.

13. Do not include question numbering in the question text.

14. Do not generate irrelevant or overly trivial questions.

15. Questions should assess understanding, reasoning,
    application and problem-solving.

APTITUDE ASSESSMENT GUIDELINES:

- Include numerical reasoning.
- Include logical reasoning.
- Include quantitative problem-solving.
- Include percentages, ratios and averages.
- Include probability where appropriate.
- Include time, work and distance problems.
- Include number patterns and interpretation.
- Do not make every question a simple calculation.

TECHNICAL ASSESSMENT GUIDELINES:

- Include programming fundamentals.
- Include SQL and DBMS.
- Include data structures and algorithms.
- Include OOP concepts.
- Include computer science fundamentals.
- Include practical technical scenarios.
- Include output prediction or logic where appropriate.
- Do not make every question definition-based.

IMPORTANT:

Generate fresh questions rather than reproducing
a fixed question bank.

Return data matching the required JSON schema.
Do not return markdown.
Do not return additional text.
"""

    return prompt


# ==========================================================
# QUESTION VALIDATION
# ==========================================================

def validate_question(question):
    """
    Validates a single generated question.

    Returns:
        True if the question is valid.
        False otherwise.
    """

    if not isinstance(question, dict):
        return False

    required_fields = [
        "question",
        "options",
        "correct_answer",
        "explanation",
        "topic",
        "difficulty",
    ]

    for field in required_fields:
        if field not in question:
            return False

    question_text = question.get("question")

    options = question.get("options")

    correct_answer = question.get("correct_answer")

    explanation = question.get("explanation")

    if not isinstance(question_text, str):
        return False

    if not question_text.strip():
        return False

    if not isinstance(options, list):
        return False

    if len(options) != 4:
        return False

    if not all(
        isinstance(option, str) and option.strip()
        for option in options
    ):
        return False

    if len(set(options)) != 4:
        return False

    if not isinstance(correct_answer, str):
        return False

    if correct_answer not in options:
        return False

    if not isinstance(explanation, str):
        return False

    if not explanation.strip():
        return False

    difficulty = question.get("difficulty", "")

    if difficulty.lower() not in [
        "easy",
        "medium",
        "hard",
    ]:
        return False

    return True


# ==========================================================
# VALIDATE COMPLETE QUESTION SET
# ==========================================================

def validate_question_set(
    questions,
    expected_count=10,
):
    """
    Validates a complete assessment question set.

    Checks:
        - Correct question count
        - Valid question structure
        - Duplicate question text
    """

    if not isinstance(questions, list):
        return False

    if len(questions) != expected_count:
        return False

    for question in questions:
        if not validate_question(question):
            return False

    normalized_questions = [
        re.sub(
            r"\s+",
            " ",
            question["question"].strip().lower(),
        )
        for question in questions
    ]

    if len(normalized_questions) != len(
        set(normalized_questions)
    ):
        return False

    return True


# ==========================================================
# LOCAL QUESTION CACHE
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent

CACHE_DIR = PROJECT_DIR / "generated_assessments"

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def get_cache_filename(
    assessment_type,
    question_count,
    difficulty,
    topics,
):
    """
    Creates a unique cache filename for an assessment.

    Identical configurations reuse the same question set.
    """

    cache_information = {
        "assessment_type": assessment_type.lower(),
        "question_count": question_count,
        "difficulty": difficulty,
        "topics": sorted(topics or []),
        "model": MODEL_NAME,
    }

    cache_string = json.dumps(
        cache_information,
        sort_keys=True,
    )

    cache_hash = hashlib.sha256(
        cache_string.encode("utf-8")
    ).hexdigest()

    return CACHE_DIR / f"{cache_hash}.json"


def load_cached_questions(
    assessment_type,
    question_count,
    difficulty,
    topics,
):
    """
    Loads an existing assessment from local storage.
    Returns None if no valid cached assessment exists.
    """

    cache_file = get_cache_filename(
        assessment_type,
        question_count,
        difficulty,
        topics,
    )

    if not cache_file.exists():
        return None

    try:
        with open(
            cache_file,
            "r",
            encoding="utf-8",
        ) as file:

            cached_data = json.load(file)

        questions = cached_data.get(
            "questions",
            []
        )

        if validate_question_set(
            questions,
            expected_count=question_count,
        ):
            return questions

    except (OSError, json.JSONDecodeError, ValueError):
        return None

    return None


def save_cached_questions(
    assessment_type,
    question_count,
    difficulty,
    topics,
    questions,
):
    """
    Saves a successfully generated assessment locally.
    """

    cache_file = get_cache_filename(
        assessment_type,
        question_count,
        difficulty,
        topics,
    )

    cache_data = {
        "assessment_type": assessment_type,
        "question_count": question_count,
        "difficulty": difficulty,
        "topics": topics,
        "questions": questions,
    }

    try:
        with open(
            cache_file,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                cache_data,
                file,
                indent=4,
                ensure_ascii=False,
            )

        return True

    except OSError:
        return False


# ==========================================================
# GENERATE QUESTIONS WITH QUOTA MANAGEMENT
# ==========================================================

def generate_questions(
    assessment_type,
    question_count=DEFAULT_QUESTION_COUNT,
    difficulty="Mixed",
    topics=None,
    force_refresh=False,
):
    """
    Generates MCQs using Gemini with local caching.

    Features:
        - Checks local cache first.
        - Avoids unnecessary API requests.
        - Stops immediately on quota errors.
        - Retries temporary server errors.
        - Saves successful assessments locally.
        - Supports deliberate fresh generation.
    """

    assessment_type = assessment_type.lower().strip()

    if assessment_type not in SUPPORTED_ASSESSMENTS:
        raise ValueError(
            "Assessment type must be aptitude or technical."
        )

    if not isinstance(question_count, int):
        raise ValueError(
            "Question count must be an integer."
        )

    if not 1 <= question_count <= 30:
        raise ValueError(
            "Question count must be between 1 and 30."
        )

    if difficulty not in [
        "Easy",
        "Medium",
        "Hard",
        "Mixed",
    ]:
        raise ValueError(
            "Invalid difficulty level."
        )

    if topics is None:
        topics = SUPPORTED_ASSESSMENTS[
            assessment_type
        ]["topics"]

    if not isinstance(topics, list) or not topics:
        raise ValueError(
            "At least one topic must be selected."
        )

    # ------------------------------------------------------
    # 1. CHECK LOCAL CACHE
    # ------------------------------------------------------

    if not force_refresh:

        cached_questions = load_cached_questions(
            assessment_type,
            question_count,
            difficulty,
            topics,
        )

        if cached_questions:

            st.info(
                "Loaded a previously generated assessment. "
                "No Gemini API request was made."
            )

            return cached_questions

    # ------------------------------------------------------
    # 2. BUILD PROMPT AND CONNECT TO GEMINI
    # ------------------------------------------------------

    prompt = build_prompt(
        assessment_type=assessment_type,
        question_count=question_count,
        difficulty=difficulty,
        topics=topics,
    )

    client = get_gemini_client()

    max_attempts = 5
    last_error = None

    # ------------------------------------------------------
    # 3. CALL GEMINI
    # ------------------------------------------------------

    for attempt in range(max_attempts):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_json_schema": QUESTION_SCHEMA,
                    "temperature": 0.8,
                },
            )

            response_text = response.text

            if not response_text:
                raise ValueError(
                    "The AI returned an empty response."
                )

            generated_data = json.loads(
                response_text
            )

            questions = generated_data.get(
                "questions",
                []
            )

            if not validate_question_set(
                questions,
                expected_count=question_count,
            ):

                raise ValueError(
                    "Generated questions failed validation."
                )

            # --------------------------------------------------
            # 4. SHUFFLE QUESTIONS AND OPTIONS
            # --------------------------------------------------

            random.shuffle(questions)

            for question in questions:

                original_answer = (
                    question["correct_answer"]
                )

                random.shuffle(
                    question["options"]
                )

                question["correct_answer"] = (
                    original_answer
                )

            # --------------------------------------------------
            # 5. SAVE GENERATED QUESTIONS
            # --------------------------------------------------

            save_cached_questions(
                assessment_type=assessment_type,
                question_count=question_count,
                difficulty=difficulty,
                topics=topics,
                questions=questions,
            )

            return questions

        except Exception as error:

            last_error = error

            error_message = str(error).lower()

            # ----------------------------------------------
            # DAILY QUOTA ERROR
            # ----------------------------------------------

            if (
                "generaterequestsperday" in error_message
                or "requests per day limit exceeded" in error_message
                or "daily quota" in error_message
            ):

                raise RuntimeError(
                    "Gemini daily free-tier quota "
                    "has been exhausted. Wait for the "
                    "quota reset. No more requests "
                    "will be attempted."
                ) from error

            # ----------------------------------------------
            # OTHER QUOTA / RATE LIMIT ERROR
            # ----------------------------------------------

            if (
                "429" in error_message
                or "resource_exhausted" in error_message
            ):

                raise RuntimeError(
                    "Gemini API rate limit reached. "
                    "Please check your usage and retry later."
                ) from error

            # ----------------------------------------------
            # RETRY ONLY TEMPORARY SERVER ERRORS
            # ----------------------------------------------

            temporary_server_error = any(
                code in error_message
                for code in [
                    "503",
                    "unavailable",
                    "500",
                    "internal server error",
                    "502",
                    "504",
                    "gateway timeout",
                ]
            )

            if temporary_server_error:

                if attempt < max_attempts - 1:

                    wait_time = 2 ** (attempt + 1)

                    st.warning(
                        "Temporary Gemini service issue. "
                        f"Retrying in {wait_time} seconds."
                    )

                    time.sleep(wait_time)

                    continue

            # Other errors should not be retried blindly.
            raise RuntimeError(
                f"AI question generation failed: {error}"
            ) from error

    raise RuntimeError(
        "Unable to generate assessment after "
        f"{max_attempts} attempts. "
        f"Last error: {last_error}"
    )




# ==========================================================
# SAFE GENERATION WRAPPER
# ==========================================================



FALLBACK_QUESTIONS = {
    "aptitude": [
        {
            "question": "A shopkeeper marks an article 40% above its cost price and offers two successive discounts of 20% and 10%. What is his profit percentage?",
            "options": ["0.8%", "2%", "4%", "8%"],
            "correct_answer": "0.8%",
            "explanation": "Assume CP = 100. MP = 140. Selling price = 140 × 0.8 × 0.9 = 100.8. Profit = 0.8%.",
            "topic": "Profit and Loss",
            "difficulty": "Hard"
        },
        {
            "question": "A can complete a task in 20 days and B in 30 days. They work together for 6 days. What fraction of the work remains?",
            "options": ["1/5", "1/3", "2/5", "1/2"],
            "correct_answer": "1/2",
            "explanation": "Combined daily work = 1/20 + 1/30 = 1/12. In 6 days they complete 6/12 = 1/2. Remaining work = 1/2.",
            "topic": "Time and Work",
            "difficulty": "Medium"
        },
        {
            "question": "A 40-litre solution contains 25% acid. How much water must be added to reduce the acid concentration to 20%?",
            "options": ["5 litres", "8 litres", "10 litres", "12 litres"],
            "correct_answer": "10 litres",
            "explanation": "Acid quantity = 40 × 25/100 = 10 litres. For 20% concentration, total volume must be 10/0.20 = 50 litres. Water added = 50 - 40 = 10 litres.",
            "topic": "Mixtures and Allegations",
            "difficulty": "Medium"
        },
        {
            "question": "The difference between compound interest and simple interest for 2 years at 10% per annum is ₹10. Find the principal.",
            "options": ["₹800", "₹900", "₹1,000", "₹1,200"],
            "correct_answer": "₹1,000",
            "explanation": "For 2 years, CI - SI = P × (R/100)^2. Therefore, 10 = P × 0.01, giving P = ₹1,000.",
            "topic": "Compound Interest",
            "difficulty": "Hard"
        },
        {
            "question": "Two fair dice are rolled simultaneously. What is the probability that their sum is 9 or greater?",
            "options": ["1/6", "5/18", "1/4", "1/3"],
            "correct_answer": "5/18",
            "explanation": "Favourable outcomes for sums 9, 10, 11 and 12 are 4 + 3 + 2 + 1 = 10. Probability = 10/36 = 5/18.",
            "topic": "Probability",
            "difficulty": "Hard"
        },
        {
            "question": "How many distinct arrangements can be formed using all the letters of the word LEVEL?",
            "options": ["20", "30", "60", "120"],
            "correct_answer": "30",
            "explanation": "LEVEL has 5 letters, with L repeated twice and E repeated twice. Arrangements = 5!/(2! × 2!) = 30.",
            "topic": "Permutation and Combination",
            "difficulty": "Hard"
        },
        {
            "question": "The ratio of a person's income to expenditure is 5:3. If the monthly savings are ₹12,000, what is the monthly income?",
            "options": ["₹24,000", "₹27,000", "₹30,000", "₹36,000"],
            "correct_answer": "₹30,000",
            "explanation": "Savings represent 2 parts. One part = 12,000/2 = 6,000. Income = 5 × 6,000 = ₹30,000.",
            "topic": "Ratio and Proportion",
            "difficulty": "Medium"
        },
        {
            "question": "The average of 8 numbers is 24. If one number, 18, is replaced by 34, what is the new average?",
            "options": ["25", "26", "27", "28"],
            "correct_answer": "26",
            "explanation": "Original sum = 8 × 24 = 192. New sum = 192 - 18 + 34 = 208. New average = 208/8 = 26.",
            "topic": "Averages",
            "difficulty": "Medium"
        },
        {
            "question": "Find the next number in the series: 2, 6, 15, 31, 56, __.",
            "options": ["82", "86", "92", "96"],
            "correct_answer": "92",
            "explanation": "The differences are 4, 9, 16, 25, which are consecutive squares. Next difference = 36. Therefore, 56 + 36 = 92.",
            "topic": "Number Series",
            "difficulty": "Hard"
        },
        {
            "question": "In a class of 60 students, 35 study Python, 30 study SQL and 15 study both. How many students study neither?",
            "options": ["5", "10", "15", "20"],
            "correct_answer": "10",
            "explanation": "Students studying at least one = 35 + 30 - 15 = 50. Neither = 60 - 50 = 10.",
            "topic": "Set Theory",
            "difficulty": "Medium"
        }
    ],

    "technical": [
        {
            "question": "Which SQL query correctly finds the second-highest distinct salary from an Employee table?",
            "options": [
                "SELECT MAX(salary) FROM Employee WHERE salary < (SELECT MAX(salary) FROM Employee);",
                "SELECT MIN(salary) FROM Employee;",
                "SELECT salary FROM Employee ORDER BY salary ASC LIMIT 2;",
                "SELECT DISTINCT salary FROM Employee;"
            ],
            "correct_answer": "SELECT MAX(salary) FROM Employee WHERE salary < (SELECT MAX(salary) FROM Employee);",
            "explanation": "The subquery finds the highest salary. The outer query finds the maximum salary strictly below it, giving the second-highest distinct value.",
            "topic": "SQL",
            "difficulty": "Hard"
        },
        {
            "question": "What is printed by the following Python code? x = [[1, 2], [3, 4]]; y = x[:]; y[0][0] = 99; print(x[0][0])",
            "options": ["1", "2", "3", "99"],
            "correct_answer": "99",
            "explanation": "A shallow copy duplicates the outer list but shares the nested lists. Modifying a nested element through y also changes x.",
            "topic": "Python",
            "difficulty": "Hard"
        },
        {
            "question": "Which combination of conditions is necessary for a deadlock to occur in an operating system?",
            "options": [
                "Mutual exclusion, hold and wait, no preemption, circular wait",
                "Paging, segmentation, swapping, scheduling",
                "Compilation, execution, linking, loading",
                "Caching, buffering, indexing, hashing"
            ],
            "correct_answer": "Mutual exclusion, hold and wait, no preemption, circular wait",
            "explanation": "The four Coffman conditions are mutual exclusion, hold and wait, no preemption and circular wait.",
            "topic": "Operating Systems",
            "difficulty": "Hard"
        },
        {
            "question": "A machine learning model performs very well on training data but poorly on unseen test data. Which problem is most likely occurring?",
            "options": ["Underfitting", "Overfitting", "Normalization", "Clustering"],
            "correct_answer": "Overfitting",
            "explanation": "Overfitting occurs when a model learns training-specific patterns, including noise, and fails to generalize to unseen data.",
            "topic": "Machine Learning",
            "difficulty": "Medium"
        },
        {
            "question": "Which normal form specifically eliminates transitive dependencies of non-key attributes on candidate keys?",
            "options": ["1NF", "2NF", "3NF", "4NF"],
            "correct_answer": "3NF",
            "explanation": "Third Normal Form removes transitive dependencies of non-key attributes on candidate keys.",
            "topic": "DBMS",
            "difficulty": "Hard"
        },
        {
            "question": "What is the time complexity of the following Python operation when performed on a list of n elements: checking whether a value exists using 'value in my_list'?",
            "options": ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
            "correct_answer": "O(n)",
            "explanation": "A list performs a sequential search in the worst case, potentially checking all n elements.",
            "topic": "Data Structures",
            "difficulty": "Medium"
        },
        {
            "question": "In Java, if two objects are considered equal using equals(), what should their hashCode() methods return?",
            "options": [
                "Always different values",
                "The same hash code",
                "Always zero",
                "A random value"
            ],
            "correct_answer": "The same hash code",
            "explanation": "The Java contract requires equal objects to have equal hash codes. Unequal objects may still have the same hash code.",
            "topic": "Java and OOP",
            "difficulty": "Hard"
        },
        {
            "question": "Which HTTP method is generally idempotent and is commonly used to replace or create a resource at a known URI?",
            "options": ["POST", "PATCH", "PUT", "CONNECT"],
            "correct_answer": "PUT",
            "explanation": "PUT is generally idempotent: repeating the same request should produce the same intended resource state.",
            "topic": "Web Technologies",
            "difficulty": "Medium"
        },
        {
            "question": "Which data structure is most suitable for implementing Breadth-First Search (BFS) in a graph?",
            "options": ["Stack", "Queue", "Heap", "Hash Table"],
            "correct_answer": "Queue",
            "explanation": "BFS explores vertices level by level. A FIFO queue maintains the order in which vertices are discovered.",
            "topic": "Data Structures",
            "difficulty": "Medium"
        },
        {
            "question": "Which ACID property ensures that a transaction is completed entirely or has no effect at all?",
            "options": ["Consistency", "Isolation", "Durability", "Atomicity"],
            "correct_answer": "Atomicity",
            "explanation": "Atomicity ensures all operations in a transaction succeed together or the transaction is rolled back.",
            "topic": "DBMS",
            "difficulty": "Medium"
        }
    ]
}





def get_fallback_questions(assessment_type, question_count, difficulty="Mixed"):
    """Return locally stored questions matching the requested difficulty."""

    assessment_type = assessment_type.lower().strip()
    difficulty = difficulty.strip().lower()

    if assessment_type not in FALLBACK_QUESTIONS:
        return None

    questions = FALLBACK_QUESTIONS[assessment_type].copy()

    if difficulty == "mixed":
        filtered_questions = questions

    elif difficulty == "easy":
        # Use Medium questions because the fallback bank
        # currently contains Medium and Hard questions only.
        filtered_questions = [
            q for q in questions
            if q["difficulty"].lower() == "medium"
        ]

    else:
        filtered_questions = [
            q for q in questions
            if q["difficulty"].lower() == difficulty
        ]

    random.shuffle(filtered_questions)

    selected_questions = filtered_questions[:question_count]

    if len(selected_questions) < question_count:
        st.info(
            f"The local question bank has only {len(selected_questions)} "
            f"questions at the selected difficulty. "
            "The assessment will continue with the available questions."
        )

    return selected_questions


def safe_generate_questions(
    assessment_type,
    question_count,
    difficulty,
    topics,
    force_refresh=False
):
    try:
        return generate_questions(
            assessment_type=assessment_type,
            question_count=question_count,
            difficulty=difficulty,
            topics=topics,
            force_refresh=force_refresh
        )

    except Exception as error:
        st.warning(
            "Gemini AI is currently unavailable. "
            "PlaceIQ is switching to its local question bank."
        )

        fallback_questions = get_fallback_questions(
    assessment_type=assessment_type,
    question_count=question_count,
    difficulty=difficulty
)

        if fallback_questions:
            st.info(
                "You are taking a locally stored fallback assessment. "
                "These questions are not dynamically generated by Gemini."
            )
            return fallback_questions

        st.error(f"Unable to load assessment questions: {error}")
        return None
