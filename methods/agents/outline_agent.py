# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified from the original PaperOrchestra to work with any model provider.

from utils.common_utils import load_md_file
from utils.llm import Part, parse_json_results
from utils.llm_backend_utils import call_llm_with_contents
import json

from methods.prompts.outline_agent import outline_agent_system_prompt


def parse_outline(response: str):
    """Returns the outline, or None (so it is retried) if the later agents cannot use it."""
    outline = parse_json_results(response)
    if not isinstance(outline, dict):
        return None

    def dicts(value):
        return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []

    def strings(value):
        return [str(v) for v in value if v] if isinstance(value, list) else []

    sections = dicts(outline.get("section_plan"))
    if not sections:
        return None
    for section in sections:
        section["subsections"] = dicts(section.get("subsections"))
        for subsection in section["subsections"]:
            for key in ("content_bullets", "citation_hints"):
                subsection[key] = strings(subsection.get(key))
    outline["section_plan"] = sections

    plan = outline.get("intro_related_work_plan")
    plan = outline["intro_related_work_plan"] = plan if isinstance(plan, dict) else {}
    for key in ("introduction_strategy", "related_work_strategy"):
        plan[key] = plan[key] if isinstance(plan.get(key), dict) else {}
    intro, related = plan["introduction_strategy"], plan["related_work_strategy"]
    intro["search_directions"] = strings(intro.get("search_directions"))
    related["subsections"] = dicts(related.get("subsections"))
    for subsection in related["subsections"]:
        subsection["limitation_search_queries"] = strings(
            subsection.get("limitation_search_queries")
        )

    outline["plotting_plan"] = [
        figure for figure in dicts(outline.get("plotting_plan")) if figure.get("figure_id")
    ]
    return outline


class OutlineAgent:
    def __init__(
        self, model_name: str = None, cutoff_date: str = "2024-10"
    ):
        self.model_name = model_name
        self.cutoff_date = cutoff_date

    def run(
        self,
        idea_file: str,
        experimental_log_file: str,
        latex_template_file: str,
        conference_guidelines_file: str,
        output_filepath: str = None,
    ):
        contents = [
            Part.from_text(
                text=outline_agent_system_prompt.format(cutoff_date=self.cutoff_date)
            ),
            Part.from_text(text="'idea.md':\n" + load_md_file(idea_file)),
            Part.from_text(
                text="'experimental_log.md':\n" + load_md_file(experimental_log_file)
            ),
            Part.from_text(
                text="'template.tex':\n" + load_md_file(latex_template_file)
            ),
            Part.from_text(text=load_md_file(conference_guidelines_file)),
        ]
        response_dict = call_llm_with_contents(
            contents=contents,
            model_name=self.model_name,
            result_parsing_func=parse_outline,
        )
        json_result = response_dict["parsed_response"]
        if output_filepath is not None:
            with open(output_filepath, "w") as f:
                json.dump(json_result, f, indent=4)
                print(f"outline.json output written to {output_filepath}")
        return json_result
