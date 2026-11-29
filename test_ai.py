
import streamlit as st

from ai_questions import safe_generate_questions


st.set_page_config(
    page_title="PlaceIQ AI Assessment",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 PlaceIQ - AI Assessment")
st.caption(
    "Dynamically generated placement assessment "
    "powered by Generative AI."
)


# ==================================================
# SESSION STATE INITIALIZATION
# ==================================================

if "generated_questions" not in st.session_state:
    st.session_state.generated_questions = None

if "assessment_submitted" not in st.session_state:
    st.session_state.assessment_submitted = False

if "assessment_answers" not in st.session_state:
    st.session_state.assessment_answers = {}


# ==================================================
# ASSESSMENT CONFIGURATION
# ==================================================

st.subheader("Assessment Configuration")

col1, col2 = st.columns(2)

with col1:
    assessment_type = st.selectbox(
        "Choose Assessment",
        ["Aptitude", "Technical"],
    )

with col2:
    difficulty = st.selectbox(
        "Choose Difficulty",
        ["Mixed", "Easy", "Medium", "Hard"],
    )

question_count = st.selectbox(
    "Number of Questions",
    [5, 10],
    index=1,
)

if assessment_type == "Aptitude":
    available_topics = [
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
    ]

else:
    available_topics = [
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
    ]


selected_topics = st.multiselect(
    "Select Topics",
    available_topics,
    default=available_topics[:5],
)


# ==================================================
# GENERATE ASSESSMENT
# ==================================================

force_refresh = st.checkbox(
    "Generate a completely fresh question set",
    value=False,
    help="This bypasses local cache and consumes a Gemini API request."
)
if st.button(
    "Generate AI Assessment",
    type="primary",
    use_container_width=True,
):

    if not selected_topics:

        st.warning(
            "Please select at least one topic."
        )

    else:

        with st.spinner(
            "Generating your AI assessment..."
        ):

            questions = safe_generate_questions(
                assessment_type=assessment_type.lower(),
                question_count=question_count,
                difficulty=difficulty,
                topics=selected_topics,
                force_refresh=force_refresh,
            )

        if questions:

            st.session_state.generated_questions = questions

            st.session_state.assessment_submitted = False

            st.session_state.assessment_answers = {}

            st.rerun()


# ==================================================
# DISPLAY ASSESSMENT
# ==================================================

questions = st.session_state.generated_questions

if questions:

    st.divider()

    st.subheader(
        f"{assessment_type} Assessment"
    )

    st.write(
        f"Total Questions: {len(questions)}"
    )

    st.info(
        "Select one answer for each question "
        "and submit when you finish."
    )

    # ----------------------------------------------
    # SHOW QUESTIONS
    # ----------------------------------------------

    with st.form("assessment_form"):

        selected_answers = {}

        for index, question in enumerate(
            questions
        ):

            st.markdown(
                f"### Question {index + 1}"
            )

            st.write(question["question"])

            selected_answers[index] = st.radio(
                "Choose your answer:",
                question["options"],
                key=f"answer_{index}",
                index=None,
            )

            st.caption(
                f"Topic: {question['topic']} | "
                f"Difficulty: {question['difficulty']}"
            )

            st.divider()

        submitted = st.form_submit_button(
            "Submit Assessment",
            type="primary",
            use_container_width=True,
        )

        if submitted:

            unanswered = [
                index
                for index, answer
                in selected_answers.items()
                if answer is None
            ]

            if unanswered:

                st.warning(
                    f"You have {len(unanswered)} "
                    "unanswered question(s). "
                    "Please answer all questions."
                )

            else:

                st.session_state.assessment_answers = (
                    selected_answers.copy()
                )

                st.session_state.assessment_submitted = True

                st.rerun()


    # ==================================================
    # EVALUATE RESULTS
    # ==================================================

    if st.session_state.assessment_submitted:

        st.divider()

        st.subheader("Assessment Results")

        correct_count = 0

        total_questions = len(questions)

        for index, question in enumerate(questions):

            user_answer = (
                st.session_state.assessment_answers[index]
            )

            correct_answer = question["correct_answer"]

            if user_answer == correct_answer:
                correct_count += 1

        score_percentage = (
            correct_count / total_questions
        ) * 100

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Correct Answers",
            f"{correct_count}/{total_questions}",
        )

        col2.metric(
            "Incorrect Answers",
            f"{total_questions - correct_count}",
        )

        col3.metric(
            "Final Score",
            f"{score_percentage:.1f}%",
        )

        st.progress(
            int(score_percentage)
        )

        if score_percentage >= 80:

            st.success(
                "Excellent performance! "
                "You have demonstrated strong understanding."
            )

        elif score_percentage >= 60:

            st.info(
                "Good performance. "
                "Continue practising to improve."
            )

        elif score_percentage >= 40:

            st.warning(
                "Average performance. "
                "Focus on the topics where you made mistakes."
            )

        else:

            st.error(
                "More practice is recommended. "
                "Revise the fundamentals and try again."
            )


        # ------------------------------------------
        # DETAILED ANSWER REVIEW
        # ------------------------------------------

        st.subheader("Detailed Answer Review")

        for index, question in enumerate(questions):

            user_answer = (
                st.session_state.assessment_answers[index]
            )

            correct_answer = question["correct_answer"]

            with st.expander(
                f"Question {index + 1}",
                expanded=False,
            ):

                st.write(question["question"])

                st.write(
                    "**Your Answer:** "
                    + user_answer
                )

                st.write(
                    "**Correct Answer:** "
                    + correct_answer
                )

                if user_answer == correct_answer:

                    st.success("Correct Answer!")

                else:

                    st.error("Incorrect Answer.")

                st.info(
                    "**Explanation:** "
                    + question["explanation"]
                )


        # ------------------------------------------
        # RETAKE ASSESSMENT
        # ------------------------------------------
        force_refresh = st.checkbox(
    "Generate a completely fresh question set",
    value=False,
    help="This bypasses local cache and consumes a Gemini API request."
    )
        if st.button(
            "Generate New Assessment",
            use_container_width=True,
        ):

            st.session_state.generated_questions = None

            st.session_state.assessment_submitted = False

            st.session_state.assessment_answers = {}

            st.rerun()
