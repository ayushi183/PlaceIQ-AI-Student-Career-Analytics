
from ai_questions import (
    get_fallback_questions,
    FALLBACK_QUESTIONS
)

# Test 1: Medium aptitude questions
medium_questions = get_fallback_questions(
    "aptitude", 5, "Medium"
)

assert len(medium_questions) == 5
assert all(q["difficulty"] == "Medium" for q in medium_questions)

# Test 2: Hard technical questions
hard_questions = get_fallback_questions(
    "technical", 5, "Hard"
)

assert len(hard_questions) == 5
assert all(q["difficulty"] == "Hard" for q in hard_questions)

# Test 3: Mixed questions
mixed_questions = get_fallback_questions(
    "aptitude", 10, "Mixed"
)

assert len(mixed_questions) == 10

# Test 4: Question structure
for question in medium_questions + hard_questions:
    assert len(question["options"]) == 4
    assert question["correct_answer"] in question["options"]
    assert question["explanation"]
    assert question["topic"]

# Test 5: Request more Hard questions than available
limited_questions = get_fallback_questions(
    "technical", 10, "Hard"
)

assert len(limited_questions) == 5
assert all(q["difficulty"] == "Hard" for q in limited_questions)

print("All fallback assessment tests passed!")
print("Medium aptitude:", len(medium_questions))
print("Hard technical:", len(hard_questions))
print("Mixed aptitude:", len(mixed_questions))
print("Limited Hard assessment:", len(limited_questions))
