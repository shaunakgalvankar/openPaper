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

import argparse
import sys
import os
import shutil
from datetime import datetime

from utils.llm import FatalLLMError, default_image_model, save_usage, target
from utils.llm.health import ready_to_write

REPO_DIR = os.path.dirname(os.path.abspath(__file__))


def main(argv=None) -> int:
    """Writes one paper. Returns 0 if it worked."""
    parser = argparse.ArgumentParser(
        description="CLI for generating a single paper from the Paper Orchestra pipeline."
    )

    parser.add_argument(
        "--raw_materials_dir",
        required=True,
        help="Directory containing the raw materials (e.g. idea and experimental log).",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory to output the generated paper. If not specified, an automatic folder is created.",
    )
    parser.add_argument(
        "--latex_template_dir",
        default=os.path.join(REPO_DIR, "templates", "iclr2025"),
        help="Directory containing the LaTeX template. Default: templates/iclr2025.",
    )
    parser.add_argument(
        "--idea_filename",
        default="idea_sparse.md",
        help="Filename of the idea document within raw_materials. Default: idea_sparse.md",
    )
    parser.add_argument(
        "--experimental_log_filename",
        default="experimental_log.md",
        help="Filename of the experimental log within raw_materials. Default: experimental_log.md",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model for every agent, as provider/model (e.g. anthropic/claude-opus-5-5, "
        "ollama/qwen3.6). Default: PAPER_MODEL in .env, or the first provider with a key.",
    )
    parser.add_argument(
        "--writer_model_name",
        default=None,
        help="LLM for writer and literature agents. Default: --model.",
    )
    parser.add_argument(
        "--reflection_model_name",
        default=None,
        help="LLM for reflection agents. Default: the writer model.",
    )
    parser.add_argument(
        "--search_model_name",
        default=os.environ.get("PAPER_SEARCH_MODEL") or None,
        help="LLM that picks papers to cite; a cheap one is fine. Default: the writer model.",
    )
    parser.add_argument(
        "--search_backend",
        choices=["auto", "scholar", "google"],
        default="auto",
        help="How papers are found: 'scholar' (Semantic Scholar, arXiv, OpenAlex) works with "
        "any model; 'google' needs Gemini; 'auto' uses Google for Gemini models.",
    )
    parser.add_argument(
        "--max_papers",
        type=int,
        default=None,
        help="Cite at most this many papers. Lower it for models with a small context.",
    )
    parser.add_argument(
        "--max_refinement_rounds",
        type=int,
        default=3,
        help="Review-and-revise rounds. Lower is faster and cheaper. Default: 3.",
    )
    parser.add_argument(
        "--num_reviews",
        type=int,
        default=3,
        help="Reviews per round. Lower is faster and cheaper. Default: 3.",
    )
    parser.add_argument(
        "--skip_checks",
        action="store_true",
        help="Do not test the models and LaTeX before starting.",
    )
    parser.add_argument(
        "--research_cutoff",
        default=None,
        help="Year-Month cutoff date for literature review (e.g., 2024-11). If not provided, defaults to current Year-Month.",
    )
    parser.add_argument(
        "--use_plotting",
        nargs="?",
        const=True,
        type=lambda x: (str(x).lower() in ["true", "1", "yes"]),
        default=False,
        help="Enable plotting agent workflow to generate figures from code.",
    )
    parser.add_argument(
        "--plotting_model_name",
        default=None,
        help="LLM for the plotting agent. Default: the writer model.",
    )
    parser.add_argument(
        "--image_model_name",
        default=None,
        help="Image model for diagrams, or 'code' to draw them with matplotlib. Default: the "
        "image model of the writer's provider if it has one, else 'code'.",
    )
    parser.add_argument(
        "--plotting_max_critic_rounds",
        type=int,
        default=3,
        help="Maximum rounds of self-correction in the plotting agent.",
    )
    parser.add_argument(
        "--max_figures",
        type=int,
        default=None,
        help="Draw at most this many figures.",
    )

    args = parser.parse_args(argv)

    if args.research_cutoff is None:
        args.research_cutoff = datetime.now().strftime("%Y-%m")

    if not os.path.exists(args.raw_materials_dir):
        print(
            f"Error: Raw materials directory '{args.raw_materials_dir}' does not exist."
        )
        return 1

    if args.output_dir:
        base_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = f"./paper_output_{timestamp}"

    try:
        args.writer_model_name = str(target(args.writer_model_name or args.model))
        args.reflection_model_name = str(
            target(args.reflection_model_name or args.model or args.writer_model_name)
        )
        args.plotting_model_name = str(
            target(args.plotting_model_name or args.model or args.writer_model_name)
        )
        args.search_model_name = str(target(args.search_model_name or args.writer_model_name))
        if args.image_model_name is None:
            args.image_model_name = default_image_model(args.writer_model_name)
    except (FatalLLMError, ValueError) as e:
        print(f"❌ {e}")
        return 1

    print("Models:")
    print(f"  writing    {args.writer_model_name}")
    print(f"  reviewing  {args.reflection_model_name}")
    print(f"  searching  {args.search_model_name}")
    if args.use_plotting:
        print(f"  plotting   {args.plotting_model_name}")
        print(f"  diagrams   {args.image_model_name}")

    if not args.skip_checks:
        models = [args.writer_model_name, args.reflection_model_name, args.search_model_name]
        if args.use_plotting:
            models.append(args.plotting_model_name)
        if not ready_to_write(models):
            return 1

    os.makedirs(base_dir, exist_ok=True)

    target_raw_materials = os.path.join(base_dir, "raw_materials")
    if os.path.abspath(target_raw_materials) != os.path.abspath(args.raw_materials_dir):
        if os.path.exists(target_raw_materials):
            shutil.rmtree(target_raw_materials)
        shutil.copytree(args.raw_materials_dir, target_raw_materials)

    if not args.use_plotting:
        has_figures = False
        figures_dir = os.path.join(args.raw_materials_dir, "figures")
        if os.path.exists(figures_dir):
            for f in os.listdir(figures_dir):
                if f.lower().endswith((".pdf", ".png", ".jpg", ".jpeg")):
                    has_figures = True
                    break

        if not has_figures:
            print("\n" + "=" * 80)
            print(
                f"⚠️ WARNING: No figures (.pdf, .png, .jpg) detected in the {figures_dir} directory."
            )
            print(
                "Since you are running WITHOUT plotting, we are using the provided materials directly."
            )
            print(
                f"Please make sure you provide all necessary figures inside {figures_dir}."
            )
            print("If figures are missing, compilation may fail.")
            print(
                f"If you don't have figures, you can use the plotting agent to generate them by running with --use_plotting."
            )
            print("=" * 80 + "\n")

    options = {
        "search_model_name": args.search_model_name,
        "search_backend": args.search_backend,
        "max_papers": args.max_papers,
        "max_refinement_rounds": args.max_refinement_rounds,
        "num_reviews": args.num_reviews,
    }
    if args.use_plotting:
        from methods.paper_writer_with_plotting import write_single_paper

        print(f"🚀 Starting Paper Generation (WITH PLOTTING) in {base_dir}")
        succeeded = write_single_paper(
            base_dir=base_dir,
            latex_template_dir=args.latex_template_dir,
            idea_filename=args.idea_filename,
            experimental_log_filename=args.experimental_log_filename,
            writer_model_name=args.writer_model_name,
            reflection_model_name=args.reflection_model_name,
            plotting_model_name=args.plotting_model_name,
            image_model_name=args.image_model_name,
            research_cutoff=args.research_cutoff,
            plotting_max_critic_rounds=args.plotting_max_critic_rounds,
            max_figures=args.max_figures,
            **options,
        )
    else:
        from methods.paper_writer import write_single_paper

        provided_figures_dir = os.path.join(args.raw_materials_dir, "figures")
        print(
            f"🚀 Starting Paper Generation (WITHOUT PLOTTING), with figures stored in {provided_figures_dir}"
        )
        succeeded = write_single_paper(
            base_dir=base_dir,
            latex_template_dir=args.latex_template_dir,
            idea_filename=args.idea_filename,
            experimental_log_filename=args.experimental_log_filename,
            writer_model_name=args.writer_model_name,
            reflection_model_name=args.reflection_model_name,
            research_cutoff=args.research_cutoff,
            **options,
        )

    save_usage(os.path.join(base_dir, "llm_usage.json"))
    if not succeeded:
        print("❌ The paper could not be written. See the messages above.")
        return 1
    print(f"✅ Your paper is ready: {os.path.join(base_dir, 'final_paper.pdf')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
