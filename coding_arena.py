import time
import base64
import requests
import streamlit as st

# Judge0 language IDs: Python 3.8.1, Java 15.0.2, C++ (GCC 9.2.0)
LANGUAGES = {
    "Python": {"id": 71, "starter": """# Read input and print the required output
n = int(input())
nums = list(map(int, input().split()))
target = int(input())

# TODO: Write your solution
""" },
    "C": {"id": 50, "starter": """#include <stdio.h>

int main(void) {
    // TODO: Read input and write your solution
    return 0;
}
""" },
    "Java": {"id": 62, "starter": """import java.util.*;

public class Main {
    public static void main(String[] args) {
        Scanner sc = new Scanner(System.in);

        // TODO: Read input and write your solution
    }
}
""" },
    "C++": {"id": 54, "starter": """#include <bits/stdc++.h>
using namespace std;

int main() {
    // TODO: Read input and write your solution
    return 0;
}
"""}
}

PROBLEMS = {
    "Two Sum (Array + Hash Map)": {
        "level": "Medium",
        "description": (
            "Given an array of integers and a target value, return the "
            "zero-based indices of two distinct elements whose sum equals "
            "the target. Print the two indices in increasing order. "
            "Exactly one valid pair is guaranteed."
        ),
        "input_format": "Line 1: n\nLine 2: n space-separated integers\nLine 3: target",
        "output_format": "Print two zero-based indices separated by one space.",
        "examples": [{"input": "4\n2 7 11 15\n9", "output": "0 1"}],
        "tests": [
            ("4\n2 7 11 15\n9", "0 1"),
            ("5\n3 2 4 8 5\n6", "1 2"),
            ("6\n1 5 3 7 9 2\n11", "4 5"),
        ],
        "starter": {
            "Python": """n = int(input())
nums = list(map(int, input().split()))
target = int(input())

# Return/print the indices of the two numbers
""",
            "C": """#include <stdio.h>
#include <stdlib.h>

int main(void) {
    int n;
    scanf("%d", &n);

    int *nums = (int *)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) scanf("%d", &nums[i]);

    int target;
    scanf("%d", &target);

    // Find and print the two zero-based indices in increasing order

    free(nums);
    return 0;
}""",
            "Java": """import java.util.*;
public class Main {
    public static void main(String[] args) {
        Scanner sc = new Scanner(System.in);
        int n = sc.nextInt();
        int[] nums = new int[n];
        for (int i = 0; i < n; i++) nums[i] = sc.nextInt();
        int target = sc.nextInt();

        // Write your solution and print two indices
    }
}""",
            "C++": """#include <bits/stdc++.h>
using namespace std;
int main() {
    int n; cin >> n;
    vector<int> a(n);
    for (int &x : a) cin >> x;
    int target; cin >> target;

    // Write your solution and print two indices
    return 0;
}"""
        }
    },
    "Valid Palindrome (Strings + Two Pointers)": {
        "level": "Medium",
        "description": (
            "Given one line of text, determine whether it is a palindrome "
            "after ignoring spaces, punctuation and letter case. Print "
            "True if it is a palindrome; otherwise print False."
        ),
        "input_format": "One line containing the text.",
        "output_format": "Print True or False.",
        "examples": [{"input": "A man, a plan, a canal: Panama", "output": "True"}],
        "tests": [
            ("A man, a plan, a canal: Panama", "True"),
            ("race a car", "False"),
            ("No 'x' in Nixon", "True"),
        ],
        "starter": {
            "Python": """text = input()

# Ignore punctuation, spaces and letter case
# Print True or False
""",
            "C": """#include <stdio.h>
#include <string.h>
#include <ctype.h>

int main(void) {
    char text[10000];

    if (fgets(text, sizeof(text), stdin) == NULL) return 0;

    // Ignore punctuation, spaces and letter case
    // Print True or False
    return 0;
}""",
            "Java": """import java.util.*;
public class Main {
    public static void main(String[] args) {
        Scanner sc = new Scanner(System.in);
        String text = sc.nextLine();

        // Ignore punctuation, spaces and letter case
        // Print True or False
    }
}""",
            "C++": """#include <bits/stdc++.h>
using namespace std;
int main() {
    string s;
    getline(cin, s);

    // Ignore punctuation, spaces and letter case
    // Print True or False
    return 0;
}"""
        }
    }
}

JUDGE0_DEFAULT_URL = "https://ce.judge0.com"

def _judge0_settings():
    """Read optional Judge0 URL and token from Streamlit secrets."""
    try:
        url = st.secrets.get("JUDGE0_API_URL", JUDGE0_DEFAULT_URL)
        token = st.secrets.get("JUDGE0_API_TOKEN", "")
    except Exception:
        url, token = JUDGE0_DEFAULT_URL, ""
    return str(url).rstrip("/"), str(token).strip()

def execute_source(source_code, language, stdin, timeout_seconds=25):
    """Submit code to Judge0 and poll until the sandbox returns a final result."""
    if language not in LANGUAGES:
        raise ValueError("Unsupported programming language.")

    base_url, api_token = _judge0_settings()
    headers = {"Content-Type": "application/json"}
    if api_token:
        headers["X-Auth-Token"] = api_token

    payload = {
        "source_code": source_code,
        "language_id": LANGUAGES[language]["id"],
        "stdin": stdin,
        "cpu_time_limit": 2,
        "wall_time_limit": 5,
        "memory_limit": 128000
    }

    response = requests.post(
        f"{base_url}/submissions/?base64_encoded=false&wait=false",
        json=payload,
        headers=headers,
        timeout=15
    )
    if response.status_code >= 400:
        raise RuntimeError(
            f"Judge0 submission request failed ({response.status_code}): "
            f"{response.text[:500]}"
        )

    token = response.json().get("token")
    if not token:
        raise RuntimeError("Judge0 did not return a submission token.")

    result_url = f"{base_url}/submissions/{token}"
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        result_response = requests.get(
            result_url,
            params={
                "base64_encoded": "true",
                "fields": "stdout,stderr,compile_output,message,status,time,memory"
            },
            headers=headers,
            timeout=15
        )
        if result_response.status_code >= 400:
            raise RuntimeError(
                f"Judge0 result request failed ({result_response.status_code}): "
                f"{result_response.text[:500]}"
            )

        result = result_response.json()

        # Judge0 returns text fields as Base64 when base64_encoded=true.
        # Decode them before displaying output or comparing test cases.
        for field in ("stdout", "stderr", "compile_output", "message"):
            encoded_value = result.get(field)
            if encoded_value:
                try:
                    result[field] = base64.b64decode(encoded_value).decode(
                        "utf-8", errors="replace"
                    )
                except Exception:
                    result[field] = str(encoded_value)

        status = result.get("status", {})
        status_id = status.get("id")

        # 1 = In Queue, 2 = Processing. Other statuses are final.
        if status_id not in (1, 2):
            return result

        time.sleep(1)

    raise TimeoutError("Code execution is taking too long. Please try again.")

def _normalise_output(value):
    return (value or "").replace("\r\n", "\n").strip()

def run_problem_tests(source_code, language, problem):
    """Run the submitted program against every private test case."""
    outcomes = []
    for index, (stdin, expected) in enumerate(problem["tests"], start=1):
        result = execute_source(source_code, language, stdin)
        status = result.get("status", {}).get("description", "Unknown")
        actual = _normalise_output(result.get("stdout"))
        expected = _normalise_output(expected)
        passed = status == "Accepted" and actual == expected

        outcomes.append({
            "test": index,
            "passed": passed,
            "status": status,
            "expected": expected,
            "actual": actual,
            "stderr": result.get("stderr"),
            "compile_output": result.get("compile_output"),
            "message": result.get("message"),
            "time": result.get("time"),
            "memory": result.get("memory")
        })
    return outcomes

def render_coding_arena():
    # Track each problem independently. A final Coding score is available
    # only after both distinct problems have been submitted.
    if "coding_problem_results" not in st.session_state:
        st.session_state["coding_problem_results"] = {}

    problem_results = st.session_state["coding_problem_results"]
    completed_problem_names = [
        name for name in PROBLEMS
        if name in problem_results
    ]
    completed_count = len(completed_problem_names)
    total_problems = len(PROBLEMS)

    if completed_count == total_problems:
        final_coding_score = round(
            sum(problem_results[name]["score"] for name in PROBLEMS)
            / total_problems,
            2
        )
        st.session_state.coding_score = final_coding_score
    else:
        # Clear any legacy "best single problem" score from earlier versions.
        st.session_state.coding_score = None

    st.header("PlaceIQ Coding Arena")
    st.write(
        "Solve placement-style programming problems, run your code in a "
        "sandbox, and submit it against automatic test cases."
    )
    st.info(
        "Code is sent to the configured Judge0 execution service for "
        "sandboxed execution. Do not submit passwords, API keys or personal data."
    )

    st.subheader("Coding Assessment Progress")
    progress_col, score_col = st.columns(2)
    progress_col.metric("Problems Completed", f"{completed_count}/{total_problems}")

    if completed_count == total_problems:
        score_col.metric("Final Coding Score", f"{st.session_state.coding_score}%")
        st.success("Both coding problems are completed. Your final coding score is the average of both problem scores.")
    elif completed_count > 0:
        score_col.metric("Final Coding Score", "Pending")
        st.info(
            f"You have completed {completed_count} of {total_problems} problems. "
            "Complete the remaining problem to receive your final coding assessment score."
        )
    else:
        score_col.metric("Final Coding Score", "Pending")
        st.caption("Submit both coding problems to generate your final coding score.")

    if completed_problem_names:
        with st.expander("View submitted problem scores"):
            for submitted_name in completed_problem_names:
                submitted_score = problem_results[submitted_name]["score"]
                st.write(f"**{submitted_name}:** {submitted_score}%")

    problem_name = st.selectbox("Choose Coding Problem", list(PROBLEMS.keys()))
    problem = PROBLEMS[problem_name]

    st.markdown(f"### {problem_name}")
    st.caption(f"Difficulty: {problem['level']}")
    st.write(problem["description"])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Input format**")
        st.code(problem["input_format"])
    with c2:
        st.markdown("**Output format**")
        st.code(problem["output_format"])

    with st.expander("View example", expanded=True):
        st.markdown("**Sample input**")
        st.code(problem["examples"][0]["input"], language="text")
        st.markdown("**Sample output**")
        st.code(problem["examples"][0]["output"], language="text")

    language = st.selectbox("Programming Language", ["C", "C++", "Java", "Python"])
    editor_key = f"coding_editor_{problem_name}_{language}"
    default_code = problem["starter"][language]

    if editor_key not in st.session_state:
        st.session_state[editor_key] = default_code

    source_code = st.text_area(
        "Code Editor",
        key=editor_key,
        height=330,
        help="Write a complete program that reads from standard input and prints the required output."
    )

    run_col, submit_col = st.columns(2)
    with run_col:
        run_clicked = st.button("▶ Run Sample", use_container_width=True)
    with submit_col:
        submit_clicked = st.button("✓ Submit Solution", use_container_width=True)

    if run_clicked:
        with st.spinner("Running your program in the sandbox..."):
            try:
                result = execute_source(
                    source_code,
                    language,
                    problem["examples"][0]["input"]
                )
                st.subheader("Sample Execution Result")
                status = result.get("status", {}).get("description", "Unknown")
                st.write(f"**Status:** {status}")
                if result.get("stdout"):
                    st.markdown("**Output**")
                    st.code(result["stdout"], language="text")
                if result.get("compile_output"):
                    st.error("Compilation output")
                    st.code(result["compile_output"])
                if result.get("stderr"):
                    st.warning("Runtime error / stderr")
                    st.code(result["stderr"])
                if result.get("message"):
                    st.caption(result["message"])
            except Exception as exc:
                st.error(f"Execution failed: {exc}")

    if submit_clicked:
        with st.spinner("Evaluating your solution against hidden test cases..."):
            try:
                outcomes = run_problem_tests(source_code, language, problem)
                passed = sum(item["passed"] for item in outcomes)
                total = len(outcomes)
                score = round((passed / total) * 100, 2)

                # Store this problem's latest submitted score separately.
                # A final coding score is calculated only when both distinct
                # problems have been submitted.
                st.session_state["coding_problem_results"][problem_name] = {
                    "score": score,
                    "passed": passed,
                    "total": total
                }

                submitted_results = st.session_state["coding_problem_results"]
                completed_names = [
                    name for name in PROBLEMS
                    if name in submitted_results
                ]

                st.session_state["coding_last_result"] = {
                    "problem": problem_name,
                    "score": score,
                    "passed": passed,
                    "total": total
                }

                if len(completed_names) == len(PROBLEMS):
                    final_score = round(
                        sum(submitted_results[name]["score"] for name in PROBLEMS)
                        / len(PROBLEMS),
                        2
                    )
                    st.session_state.coding_score = final_score
                else:
                    st.session_state.coding_score = None

                st.subheader("Submission Results")
                m1, m2 = st.columns(2)
                m1.metric("Test Cases Passed", f"{passed}/{total}")
                m2.metric("Problem Score", f"{score}%")
                st.progress(score / 100)

                for item in outcomes:
                    if item["passed"]:
                        st.success(f"Test {item['test']}: Passed")
                    else:
                        st.error(
                            f"Test {item['test']}: {item['status']} "
                            "(output did not match expected result)"
                        )
                        if item["compile_output"]:
                            st.code(item["compile_output"])
                        elif item["stderr"]:
                            st.code(item["stderr"])
                        else:
                            st.caption(f"Expected: {item['expected']} | Got: {item['actual']}")

                current_results = st.session_state["coding_problem_results"]
                completed_names = [
                    name for name in PROBLEMS
                    if name in current_results
                ]

                if len(completed_names) == len(PROBLEMS):
                    st.success(
                        f"Both problems completed. Final Coding Assessment Score: "
                        f"{st.session_state.coding_score}% "
                        "(average of both problem scores)."
                    )
                else:
                    st.info(
                        f"Progress: {len(completed_names)}/{len(PROBLEMS)} problems completed. "
                        "Your final Coding Assessment score will appear after you submit "
                        "the remaining problem."
                    )
            except Exception as exc:
                st.error(f"Submission evaluation failed: {exc}")
