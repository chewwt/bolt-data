# for training
# eval uses first one only

def get_math_prompts(
    problem,
    rng=None,
    prompt_sol_header: bool = False,
    final_answer_only: bool = False
):
    if final_answer_only:
        options = [
            f"Solve the problem.\n\nOutput ONLY the final answer.\n\nProblem:\n{problem}"
        ]
    else:
        options = [
            f"Solve the following math problem efficiently and clearly:\n\n- For simple problems (2 steps or fewer):\nProvide a concise solution with minimal explanation.\n\n- For complex problems (3 steps or more):\nUse this step-by-step format:\n\n## Step 1: [Concise description]\n[Brief explanation and calculations]\n\n## Step 2: [Concise description]\n[Brief explanation and calculations]\n\n...\n\nRegardless of the approach, always conclude with:\n\nTherefore, the final answer is: $\\boxed{{answer}}$.\n\nWhere [answer] is just the final number or expression that solves the problem.\n\nProblem:\n{problem}",
            f"Solve the problem efficiently, with minimal and concise steps.\n\nWrite the final answer at the end as: $\\boxed{{answer}}$\n\nProblem:\n{problem}",
            f"Problem:\n{problem}\n\nSolve the problem concisely, using step-by-step reasoning only if needed.\n\nFinally, put the final answer inside: $\\boxed{{answer}}$",
            f"Problem:\n{problem}\n\nProvide a solution to the problem. \n\n- For simple problems, give the answer directly with minimal reasoning.\n- For complex problems, break your reasoning into steps.\n- Always present the final answer in $\\boxed{{answer}}$",
            f"{problem}\n\nLet's think step by step, and put the final answer inside $\\boxed{{}}$.",
        ]

    if rng is None:
        choice = options[0]
    else:
        choice = rng.choice(options)

    if prompt_sol_header:
        choice += "\n\nFinal answer:\n"

    return choice
