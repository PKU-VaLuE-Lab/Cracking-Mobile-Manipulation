"""RoboCasa365 prompt bundle assembly (Paper Appendix D.4)."""
from __future__ import annotations

from robots.robocasa import prompts as robocasa_prompt
from rpent.context.prompt_utils import PromptNode


def system_prompt() -> dict[str, PromptNode]:
    """Return the structured system prompt tree matching Paper Appendix D.4."""
    return {
        "Preamble": robocasa_prompt.PREAMBLE,
        "Task_Execution": robocasa_prompt.TASK_EXECUTION,
        "Demonstration_Guidance": robocasa_prompt.DEMONSTRATION_GUIDANCE,
        "Visual_Memory": robocasa_prompt.VISUAL_MEMORY,
        "Geometric_Skills": robocasa_prompt.GEOMETRIC_SKILLS,
        "Failure_Recovery": robocasa_prompt.FAILURE_RECOVERY,
    }


def user_prompt() -> dict[str, PromptNode]:
    """Return the first user message tree."""
    return {
        "Task": """
        - task: {{task_name}} / {{split}}
        - seed: {{seed}}
        - output_dir: {{output_dir}}
        """,
        "Mode": robocasa_prompt.USER_MODE,
    }
