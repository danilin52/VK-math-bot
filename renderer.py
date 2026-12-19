import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import re
import os

class FormulaRenderer:
    @staticmethod
    def _render_line(ax, y_pos, line: str, step_y: float):
        line = line.strip()
        if not line:
            return

        def clean_formula(s):
            s = re.sub(r'\\text\{[^}]*\}', '', s)
            return (s.replace('\\left', '')
                     .replace('\\right', '')
                     .replace('\\,', ' ')
                     .replace('\\textstyle', '')
                     .replace('\\displaystyle', '')
                     .strip())

        text_match = re.match(r'^\\text\{([^}]*)\}\s*(.*)', line)
        full_text = re.match(r'^\\text\{([^}]*)\}$', line.strip())
        if full_text:
            label = full_text.group(1).strip()
            ax.text(0.5, y_pos, label,
                    fontsize=12, ha='center', va='center',
                    family='DejaVu Sans', color='#555555', style='italic')
        elif text_match:
            label = text_match.group(1).strip()
            formula = clean_formula(text_match.group(2).strip())
            ax.text(0.04, y_pos, label,
                    fontsize=12, ha='left', va='center',
                    family='DejaVu Sans', color='#34495e')
            if formula:
                ax.text(0.96, y_pos, f"${formula}$",
                        fontsize=13, ha='right', va='center',
                        family='serif', color='black')
        else:
            formula = clean_formula(line)
            ax.text(0.5, y_pos, f"${formula}$",
                    fontsize=13, ha='center', va='center',
                    family='serif', color='black')

    @staticmethod
    def _generate_matplotlib(lines_list: list, title: str, out_path: str = "answer.png"):
        try:
            num_lines = len(lines_list)
            height = max(5, 2 + num_lines * 0.8)
            fig = plt.figure(figsize=(10, height))
            ax = fig.add_subplot(111)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            ax.text(0.5, 0.95, title,
                    fontsize=16, ha='center', va='top',
                    family='DejaVu Sans', weight='bold', color='#2c3e50')
            step_y = 0.78 / (num_lines + 1)
            current_y = 0.88 - step_y
            for line in lines_list:
                FormulaRenderer._render_line(ax, current_y, line, step_y)
                current_y -= step_y
            plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
            size = os.path.getsize(out_path)
            if size > 500:
                print(f"✅ Картинка сгенерирована ({size} байт)")
                return out_path
            print("❌ Картинка слишком маленькая")
            return None
        except Exception as e:
            print(f"❌ Ошибка matplotlib: {e}")
            import traceback
            traceback.print_exc()
            return None

    @staticmethod
    def create_simple_image(orig: str, ans: str, out_path: str = "answer.png"):
        clean_orig = (orig.replace('$', '')
                         .replace('\\textstyle', '')
                         .replace('\\displaystyle', '')
                         .rstrip(';.,').strip())
        clean_ans = ans.replace('$', '').replace('\\textstyle', '').replace('\\displaystyle', '').strip()
        latex_str = f"{clean_orig} = {clean_ans}"
        return FormulaRenderer._generate_matplotlib([latex_str], "Результат", out_path)

    @staticmethod
    def create_steps_image(steps_latex: str, out_path: str = "answer_steps.png"):
        clean_steps = steps_latex.replace('$', '').strip()
        lines = [l.strip() for l in re.split(r'\s*\\\\\s*', clean_steps) if l.strip()]
        return FormulaRenderer._generate_matplotlib(lines, "Пошаговое решение", out_path)