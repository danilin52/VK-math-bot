import sympy as sp
from sympy.parsing.latex import parse_latex
import re

x = sp.Symbol('x')
y_func = sp.Function('y')

TASK_TITLES = {
    "limit": "Предел",
    "integral": "Интеграл",
    "derivative": "Производная",
    "equation": "Уравнение",
    "ode": "ОДУ",
    "series": "Ряд",
    "simplify": "Упрощение",
    "unknown": "Неизвестно",
}

_FUNC_NAMES = (
    "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "sin", "cos", "tan", "cot", "sec", "csc", "ln", "log", "exp", "sqrt",
)


class MathSolver:
    def __init__(self):
        print("🧮 Инициализация математического решателя...")

    @staticmethod
    def prepare_text_input(text: str) -> str:
        """Приводит формулу, введённую пользователем текстом, к LaTeX.

        Поддерживаются как LaTeX-записи (\\frac{...}{...}, \\int_{0}^{1} ...),
        так и упрощённая запись: x^2-5x+6=0, sin(x)/x, lim_{x->0} ...
        """
        s = text.strip()
        # убираем обрамление $...$, $$...$$, `...` и блоки кода
        s = re.sub(r'^```[a-zA-Z]*\s*|\s*```$', '', s).strip()
        s = s.strip('`').strip()
        if s.startswith('$$') and s.endswith('$$'):
            s = s[2:-2]
        elif s.startswith('$') and s.endswith('$'):
            s = s[1:-1]
        s = s.replace('\u2212', '-').replace('\u2013', '-').replace('\u2014', '-')
        s = s.replace('\u00b7', r'\cdot ').replace('\u00d7', r'\times ')
        s = s.replace('\u221e', r'\infty ').replace('\u2192', r' \to ')
        s = re.sub(r'\binfinity\b', r'\\infty', s)
        s = re.sub(r'\s*->\s*', r' \\to ', s)
        s = re.sub(r'\\to(?=[A-Za-z0-9])', r'\\to ', s)
        # lim_{...}, sum_{...}, int_{...} без обратного слеша
        s = re.sub(r'(?<!\\)\blim\s*_', r'\\lim_', s)
        s = re.sub(r'(?<!\\)\bsum\s*_', r'\\sum_', s)
        s = re.sub(r'(?<!\\)\bint\s*(?=_|\^| )', r'\\int', s)
        # имена функций без обратного слеша: sin(x) -> \sin(x)
        funcs = "|".join(_FUNC_NAMES)
        s = re.sub(r'(?<!\\)\b(' + funcs + r')\s*\(', r'\\\1(', s)
        s = re.sub(r'(?<!\\)\b(' + funcs + r')\s+(?=[a-zA-Z])', r'\\\1 ', s)
        # y'' -> y'' (штрихи Лейбница не поддерживаются parse_latex)
        s = ' '.join(s.split()).strip()
        return s

    def _clean_latex(self, latex_expr: str) -> str:
        clean = latex_expr
        for cmd in ("\\textstyle", "\\displaystyle", "\\scriptstyle", "\\limits"):
            clean = clean.replace(cmd, "")
        clean = re.sub(r'\\operatorname\*?\s*\{\s*lim\s*\}', r'\\lim', clean)
        clean = re.sub(r'\\mathrm\{d\}', 'd', clean)
        clean = clean.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
        clean = clean.rstrip(';.,:!?')
        return ' '.join(clean.split()).strip()

    @staticmethod
    def _steps_to_str(steps: list[str]) -> str:
        return " \\\\ ".join(steps)

    @staticmethod
    def _sol_latex(solutions) -> str:
        if not solutions:
            return "\\text{нет решений}"
        parts = [sp.latex(s) for s in solutions]
        if len(parts) == 1:
            return parts[0]
        return ",\\; ".join(parts)

    def _detect_type(self, clean: str, expr) -> str:
        if expr is not None and expr.has(sp.Derivative):
            if isinstance(expr, sp.Equality):
                return "ode"
            if expr.has(y_func):
                return "ode"
            return "derivative"
        if "\\sum" in clean:
            return "series"
        if "\\lim" in clean:
            return "limit"
        if expr is None:
            return "unknown"
        if isinstance(expr, sp.Integral) or expr.has(sp.Integral):
            return "integral"
        if expr.has(sp.Derivative):
            return "derivative"
        if isinstance(expr, sp.Equality):
            return "equation"
        return "simplify"

    def _solve_limit(self, clean: str) -> tuple[str, str]:
        limit_val = sp.oo
        point_match = re.search(r'\\lim_\s*\{[^}]*\\to\s*([^}]+)\}', clean)
        if point_match:
            point_str = point_match.group(1).strip()
            point_str = point_str.replace('\\infty', 'oo').replace('-oo', '-oo')
            try:
                limit_val = sp.sympify(point_str)
            except Exception:
                limit_val = sp.oo
        expr_match = re.search(r'\\lim_\s*\{[^}]+\}\s*(.+)', clean)
        raw_expr = expr_match.group(1).strip() if expr_match else clean.split('\\lim')[-1].strip()
        raw_expr = raw_expr.replace('\\left(', '(').replace('\\right)', ')')
        try:
            func = parse_latex(raw_expr).subs(sp.Symbol('e'), sp.E)
        except Exception as e:
            print(f"⚠️ parse_latex для предела: {e}")
            fallback = (raw_expr
                        .replace('\\frac{', '(').replace('}{', '/')
                        .replace('}', ')').replace('^', '**'))
            func = sp.sympify(fallback)
        result = sp.limit(func, x, limit_val)
        limit_point_latex = sp.latex(limit_val)
        steps = [
            f"L = \\lim_{{x \\to {limit_point_latex}}} {sp.latex(func)}",
            f"\\text{{Подставляем предельное значение:}}",
            f"L = {sp.latex(result)}",
        ]
        return self._steps_to_str(steps), sp.latex(result)

    def _solve_integral(self, expr: sp.Expr) -> tuple[str, str]:
        is_definite = (isinstance(expr, sp.Integral)
                       and len(expr.args[1]) == 3)
        if is_definite:
            func, (var, a, b) = expr.args[0], expr.args[1]
            antideriv = sp.integrate(func, var)
            result = sp.integrate(func, (var, a, b))
            steps = [
                f"I = \\int_{{{sp.latex(a)}}}^{{{sp.latex(b)}}} {sp.latex(func)}\\, d{sp.latex(var)}",
                f"\\text{{Первообразная: }} F({sp.latex(var)}) = {sp.latex(antideriv)}",
                f"I = F({sp.latex(b)}) - F({sp.latex(a)})",
                f"I = {sp.latex(result)}",
            ]
            return self._steps_to_str(steps), sp.latex(result)
        func = expr.args[0] if isinstance(expr, sp.Integral) else expr
        expanded = sp.expand(func)
        steps = [f"I = \\int {sp.latex(func)}\\, dx"]
        if expanded != func:
            steps.append(f"= \\int {sp.latex(expanded)}\\, dx")
        terms = sp.Add.make_args(expanded)
        if len(terms) > 1:
            term_integrals = " + ".join(sp.latex(sp.integrate(t, x)) for t in terms)
            steps.append(f"= {term_integrals} + C")
        final = sp.integrate(func, x)
        steps.append(f"= {sp.latex(final)} + C")
        return self._steps_to_str(steps), sp.latex(final) + " + C"

    def _solve_derivative(self, expr: sp.Expr) -> tuple[str, str]:
        if isinstance(expr, sp.Equality):
            deriv_expr = expr.rhs if expr.rhs.has(sp.Derivative) else expr.lhs
        else:
            deriv_expr = expr
        if isinstance(deriv_expr, sp.Derivative):
            func = deriv_expr.args[0]
            var = deriv_expr.args[1][0]
            order = deriv_expr.args[1][1] if len(deriv_expr.args[1]) > 1 else 1
        else:
            func = deriv_expr
            var = x
            order = 1
        result = sp.diff(func, var, order)
        order_label = "'" * order if order <= 3 else f"^{{({order})}}"
        steps = [
            f"y = {sp.latex(func)}",
            f"y{order_label} = \\frac{{d^{order}}}{{d{sp.latex(var)}^{order}}}\\left({sp.latex(func)}\\right)",
            f"y{order_label} = {sp.latex(result)}",
        ]
        return self._steps_to_str(steps), sp.latex(result)

    def _solve_equation(self, expr: sp.Equality) -> tuple[str, str]:
        steps = [f"\\text{{Дано: }} {sp.latex(expr)}"]
        eq = expr.lhs - expr.rhs
        if eq != 0:
            steps.append(f"\\text{{Перенос в левую часть: }} {sp.latex(eq)} = 0")
        try:
            poly = sp.Poly(eq, x)
            deg = poly.degree()
            if deg == 1:
                steps.append("\\text{Линейное уравнение}")
                a_coef, b_coef = poly.all_coeffs()
                steps.append(
                    f"{sp.latex(a_coef)} x = {sp.latex(-b_coef)}"
                )
                steps.append(
                    f"x = {sp.latex(sp.Rational(-b_coef, a_coef))}"
                )
            elif deg == 2:
                a_coef, b_coef, c_coef = poly.all_coeffs()
                steps.append(
                    f"\\text{{Квадратное уравнение: }}"
                    f"{sp.latex(a_coef)}x^2 + {sp.latex(b_coef)}x + {sp.latex(c_coef)} = 0"
                )
                D = b_coef**2 - 4*a_coef*c_coef
                steps.append(
                    f"D = ({sp.latex(b_coef)})^2 - 4 \\cdot {sp.latex(a_coef)} \\cdot {sp.latex(c_coef)} = {sp.latex(D)}"
                )
                if D > 0:
                    steps.append("D > 0 \\Rightarrow \\text{два вещественных корня}")
                    steps.append(
                        f"x_{{1,2}} = \\frac{{-({sp.latex(b_coef)}) \\pm \\sqrt{{{sp.latex(D)}}}}}{{{sp.latex(2*a_coef)}}}"
                    )
                elif D == 0:
                    steps.append("D = 0")
                else:
                    steps.append("D < 0")
        except Exception:
            pass
        solutions = sp.solve(eq, x)
        sol_str = self._sol_latex(solutions)
        steps.append(f"x = {sol_str}")
        return self._steps_to_str(steps), sol_str

    def _solve_ode(self, expr: sp.Expr) -> tuple[str, str]:
        steps = [f"\\text{{ОДУ: }} {sp.latex(expr)}"]
        if not isinstance(expr, sp.Equality):
            ode_eq = sp.Eq(expr, 0)
        else:
            ode_eq = expr
        _y_sym = sp.Symbol('y')
        if ode_eq.has(_y_sym) and not ode_eq.has(y_func):
            ode_eq = ode_eq.subs(_y_sym, y_func(x))
        ode_lhs = ode_eq.lhs - ode_eq.rhs
        max_order = 0
        for d in ode_lhs.atoms(sp.Derivative):
            order = sum(o for _, o in d.args[1:])
            max_order = max(max_order, order)
        if max_order == 1:
            steps.append("\\text{Уравнение первого порядка}")
            lhs_expr = ode_eq.lhs - ode_eq.rhs
            y = y_func(x)
            try:
                dy = sp.Symbol('dy')
                separated = sp.separatevars(lhs_expr.subs(
                    sp.Derivative(y_func(x), x), dy), [x, dy]
                )
                if separated:
                    steps.append("\\text{Метод: разделение переменных}")
            except Exception:
                pass
        elif max_order == 2:
            steps.append("\\text{Уравнение второго порядка}")
            y = y_func(x)
            coeffs_ok = True
            for d in ode_lhs.atoms(sp.Derivative):
                coef = ode_lhs.coeff(d)
                if coef.has(x):
                    coeffs_ok = False
                    break
            if coeffs_ok:
                steps.append("\\text{Линейное с постоянными коэффициентами}")
        else:
            steps.append(f"\\text{{Порядок уравнения: }} {max_order}")
        try:
            sol = sp.dsolve(ode_eq, y_func(x))
            steps.append(f"\\text{{Общее решение:}}")
            steps.append(sp.latex(sol))
            result_str = sp.latex(sol)
        except Exception as e:
            print(f" dsolve не смог решить: {e}")
            steps.append(f"\\text{{Не удалось найти аналитическое решение}}")
            result_str = "\\text{нет аналитического решения}"
        return self._steps_to_str(steps), result_str

    def _solve_series(self, clean: str) -> tuple[str, str]:
        lower_match = re.search(
            r'\\sum_\s*\{([a-zA-Z])\s*=\s*([^}]+)\}', clean
        )
        upper_match = re.search(
            r'\\sum_\s*\{[^}]+\}\s*\^\s*\{([^}]+)\}', clean
        )
        body_match = re.search(
            r'\\sum_\s*\{[^}]+\}\s*(?:\^\s*\{[^}]+\})?\s*(.+)', clean
        )
        sum_var_name = lower_match.group(1) if lower_match else 'n'
        sum_var = sp.Symbol(sum_var_name, positive=True, integer=True)
        start_val = sp.Integer(1)
        if lower_match:
            try:
                start_val = sp.sympify(lower_match.group(2))
            except Exception:
                pass
        upper_raw = upper_match.group(1).strip() if upper_match else '\\infty'
        upper_raw = upper_raw.replace('\\infty', 'oo').replace('infty', 'oo')
        try:
            upper_val = sp.sympify(upper_raw)
        except Exception:
            upper_val = sp.oo
        is_infinite = (upper_val == sp.oo)
        raw_body = body_match.group(1).strip() if body_match else clean
        if raw_body.startswith('{') and raw_body.endswith('}'):
            raw_body = raw_body[1:-1].strip()
        try:
            term_expr = parse_latex(raw_body)
        except Exception as e:
            print(f"⚠️ parse_latex для ряда: {e}")
            term_expr = sp.sympify(
                raw_body.replace('^', '**').replace('{', '').replace('}', '')
            )
        plain_var = sp.Symbol(sum_var_name)
        if plain_var != sum_var:
            term_expr = term_expr.subs(plain_var, sum_var)
        print(f"🔍 term_expr = {term_expr}, free_symbols = {term_expr.free_symbols}")
        steps = [
            f"S = \\sum_{{{sp.latex(sum_var)}={sp.latex(start_val)}}}^{{{sp.latex(upper_val)}}} {sp.latex(term_expr)}"
        ]
        series_obj = sp.Sum(term_expr, (sum_var, start_val, upper_val))
        if is_infinite:
            steps.append("\\text{Проверяем сходимость:}")
            try:
                converges = series_obj.is_convergent()
                if converges == True:
                    steps.append("\\text{Ряд сходится}")
                elif converges == False:
                    steps.append("\\text{Ряд расходится}")
                else:
                    steps.append("\\text{Сходимость не удалось определить}")
            except Exception as e:
                print(f"⚠️ is_convergent: {e}")
                converges = None
                steps.append("\\text{Не удалось проверить сходимость автоматически}")
            if converges == True:
                steps.append("\\text{Вычисляем сумму ряда:}")
                try:
                    result = series_obj.doit()
                    result_simplified = sp.simplify(result)
                    steps.append(f"S = {sp.latex(result_simplified)}")
                    result_str = sp.latex(result_simplified)
                except Exception as e:
                    print(f"⚠️ Sum.doit(): {e}")
                    steps.append("\\text{Не удалось вычислить сумму в замкнутой форме}")
                    result_str = "\\text{сходится, сумма не найдена}"
            else:
                result_str = "\\text{ряд расходится}" if converges == False else "\\text{сходимость неизвестна}"

        else:
            steps.append("\\text{Вычисляем конечную сумму:}")
            try:
                result = series_obj.doit()
                result_simplified = sp.simplify(result)
                steps.append(f"S = {sp.latex(result_simplified)}")
                result_str = sp.latex(result_simplified)
            except Exception as e:
                print(f"⚠️ Конечная сумма: {e}")
                steps.append("\\text{Не удалось вычислить}")
                result_str = "\\text{не вычислено}"
        return self._steps_to_str(steps), result_str

    def _solve_simplify(self, expr: sp.Expr) -> tuple[str, str]:
        expanded = sp.expand(expr)
        result = sp.simplify(expr)
        steps = [
            f"\\text{{Исходное: }} {sp.latex(expr)}",
        ]
        if expanded != expr:
            steps.append(f"\\text{{После раскрытия скобок: }} {sp.latex(expanded)}")
        steps.append(f"\\text{{Упрощённое: }} {sp.latex(result)}")
        return self._steps_to_str(steps), sp.latex(result)

    _FAILED_ANSWERS = (
        "Error",
        "\\text{нет аналитического решения}",
        "\\text{сходимость неизвестна}",
        "\\text{не вычислено}",
    )

    def solve_task(self, latex_expr: str) -> dict:
        """Решает задачу и возвращает словарь с шагами, ответом и типом задачи.

        Результат: {"steps": str, "answer": str, "task_type": str,
                    "title": str, "ok": bool}
        """
        task_type = "unknown"
        try:
            clean = self._clean_latex(latex_expr)
            print(f" Очищенный LaTeX: {clean}")
            if "\\sum" in clean:
                print(" Тип: ряд")
                task_type = "series"
                steps, answer = self._solve_series(clean)
            elif "\\lim" in clean:
                print(" Тип: предел")
                task_type = "limit"
                steps, answer = self._solve_limit(clean)
            else:
                expr = parse_latex(clean).subs(sp.Symbol('e'), sp.E)
                print(f" Распарсено: {expr}, тип: {type(expr)}")
                task_type = self._detect_type(clean, expr)
                print(f" Тип задачи: {task_type}")
                if task_type == "ode":
                    steps, answer = self._solve_ode(expr)
                elif task_type == "integral":
                    steps, answer = self._solve_integral(expr)
                elif task_type == "derivative":
                    steps, answer = self._solve_derivative(expr)
                elif task_type == "equation":
                    steps, answer = self._solve_equation(expr)
                else:
                    task_type = "simplify"
                    steps, answer = self._solve_simplify(expr)
            return {
                "steps": steps,
                "answer": answer,
                "task_type": task_type,
                "title": TASK_TITLES.get(task_type, task_type),
                "ok": answer not in self._FAILED_ANSWERS,
            }
        except Exception as e:
            print(f"❌ Общая ошибка: {e}")
            import traceback
            traceback.print_exc()
            return {
                "steps": f"\\text{{Ошибка: {e}}}",
                "answer": "Error",
                "task_type": task_type,
                "title": TASK_TITLES.get(task_type, task_type),
                "ok": False,
            }

    def solve_with_steps(self, latex_expr: str) -> tuple[str, str]:
        result = self.solve_task(latex_expr)
        return result["steps"], result["answer"]