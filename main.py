"""
Analizador sintáctico predictivo LL(1) generado automáticamente a partir de una gramática.

Uso interactivo : python3 analizador.py
Con archivos    : python3 analizador.py <gramatica.txt> [<entrada.txt>]
"""

import sys
import os
import re
from ll1_sets import (
    parse_grammar,
    compute_first,
    compute_follow,
    compute_predict,
    is_nonterminal,
    first_of_sequence,
    EPSILON,
    EOF,
)

# ─── Patrones para terminales "categoría" ────────────────────────────────────

SPECIAL_PATTERNS: dict[str, str] = {
    "id":     r"[a-zA-Z_][a-zA-Z0-9_]*",
    "number": r"\d+(?:\.\d+)?",
    "entero": r"\d+",
    "real":   r"\d+\.\d+",
    "string": r'"[^"]*"|\'[^\']*\'',
    "cadena": r'"[^"]*"|\'[^\']*\'',
    "char":   r"'[^']'",
}


# ─── Token ───────────────────────────────────────────────────────────────────

class Token:
    __slots__ = ("type", "lexeme", "line", "col")

    def __init__(self, type_: str, lexeme: str, line: int, col: int):
        self.type   = type_
        self.lexeme = lexeme
        self.line   = line
        self.col    = col

    def __repr__(self):
        return f"Token({self.type!r}, {self.lexeme!r}, {self.line}:{self.col})"


# ─── Léxico ──────────────────────────────────────────────────────────────────

class LexerError(Exception):
    def __init__(self, msg: str):
        super().__init__(msg)


class Lexer:
    """Tokenizador construido automáticamente a partir de los terminales de la gramática."""

    def __init__(self, terminals: set[str]):
        specials: list[tuple[str, str]] = []
        literals: list[str] = []

        for t in terminals:
            if t in (EPSILON, EOF):
                continue
            if t in SPECIAL_PATTERNS:
                specials.append((t, SPECIAL_PATTERNS[t]))
            else:
                literals.append(t)

        # Los literales más largos primero para evitar coincidencias parciales
        literals.sort(key=len, reverse=True)

        self.rules: list[tuple[str, re.Pattern]] = []
        for t in literals:
            self.rules.append((t, re.compile(re.escape(t))))
        for t, pat in specials:
            self.rules.append((t, re.compile(pat)))

    def tokenize(self, text: str) -> list[Token]:
        tokens: list[Token] = []
        pos, line, col = 0, 1, 1

        while pos < len(text):
            c = text[pos]

            if c == "\n":
                line += 1; col = 1; pos += 1; continue
            if c in " \t\r":
                col += 1; pos += 1; continue

            # Comentario de una línea: // hasta fin de línea
            if text[pos:pos+2] == "//":
                while pos < len(text) and text[pos] != "\n":
                    pos += 1
                continue

            # Comentario multilínea: /* ... */
            if text[pos:pos+2] == "/*":
                pos += 2; col += 2
                while pos < len(text):
                    if text[pos] == "\n":
                        line += 1; col = 1; pos += 1
                    elif text[pos:pos+2] == "*/":
                        pos += 2; col += 2; break
                    else:
                        col += 1; pos += 1
                continue

            for ttype, pattern in self.rules:
                m = pattern.match(text, pos)
                if m:
                    lexeme = m.group(0)
                    tokens.append(Token(ttype, lexeme, line, col))
                    for ch in lexeme:
                        if ch == "\n":
                            line += 1; col = 1
                        else:
                            col += 1
                    pos = m.end()
                    break
            else:
                raise LexerError(
                    f"<{line}:{col}> Error léxico: símbolo no reconocido '{c}'"
                )

        if tokens and tokens[-1].lexeme != "\n":
            line += 1
            col = 1

        tokens.append(Token(EOF, EOF, line, col))
        return tokens


# ─── Tabla LL(1) ─────────────────────────────────────────────────────────────

def build_table(
    productions: dict[str, list[list[str]]],
    predict:     dict[tuple[str, int], set[str]],
) -> tuple[dict[tuple[str, str], list[str]], list[str]]:
    """Construye M[A, a]. Devuelve (tabla, lista_de_conflictos)."""
    table:     dict[tuple[str, str], list[str]] = {}
    conflicts: list[str] = []

    for (head, idx), pred_set in predict.items():
        alt = productions[head][idx]
        for terminal in pred_set:
            key = (head, terminal)
            if key in table:
                existing = " ".join(table[key])
                incoming = " ".join(alt)
                conflicts.append(
                    f"  Conflicto en M[{head}, {terminal}]: "
                    f"'{existing}'  vs  '{incoming}'"
                )
            else:
                table[key] = alt

    return table, conflicts


# ─── Error sintáctico ────────────────────────────────────────────────────────

class SyntaxErr:
    def __init__(self, line: int, col: int, found: str, expected: list[str]):
        self.line     = line
        self.col      = col
        self.found    = found
        self.expected = expected

    def __str__(self) -> str:
        def _label(t: str) -> str:
            pretty = {
                "number": "valor_numérico",
                "entero": "valor_numérico",
                "real":   "valor_numérico",
                "string": "cadena_de_caracteres",
                "cadena": "cadena_de_caracteres",
                "char":   "cadena_de_caracteres",
            }

            value = "final de archivo" if t == EOF else pretty.get(t, t)
            if value.startswith('"') and value.endswith('"'):
                return value
            return f"\"{value}\""

        found_label = _label(self.found)
        exp = ", ".join(_label(e) for e in self.expected)

        return (
            f"<{self.line}:{self.col}> Error sintactico: "
            f"se encontro: {found_label}; "
            f"se esperaba: {exp}."
        )


# ─── Analizador ──────────────────────────────────────────────────────────────

class Parser:
    """Analizador predictivo LL(1) con recuperación de errores en modo pánico."""

    def __init__(
        self,
        table:       dict[tuple[str, str], list[str]],
        start:       str,
        productions: dict[str, list[list[str]]],
        follow:      dict[str, set[str]],
        first:       dict[str, set[str]],
    ):
        self.table       = table
        self.start       = start
        self.productions = productions
        self.follow      = follow
        self.first       = first

    def _expected_from_stack(self, stack: list[str]) -> list[str]:
        """FIRST de la secuencia restante en la pila — todos los tokens válidos ahora."""
        expected: set[str] = set()
        for sym in reversed(stack):          # de tope a fondo
            if sym == EOF:
                expected.add(EOF)
                break
            if not is_nonterminal(sym):      # terminal: debe aparecer next
                expected.add(sym)
                break
            fi = self.first.get(sym, set())
            expected.update(fi - {EPSILON})
            if EPSILON not in fi:            # no puede desaparecer → parar
                break
        return sorted(expected - {EOF})

    def parse(self, tokens: list[Token]) -> list[SyntaxErr]:
        stack:  list[str]      = [EOF, self.start]
        errors: list[SyntaxErr] = []
        idx = 0

        def tok() -> Token:
            return tokens[min(idx, len(tokens) - 1)]

        while stack:
            top = stack[-1]
            cur = tok()

            # ── Fin de pila ──────────────────────────────────────────────────
            if top == EOF:
                if cur.type != EOF:
                    errors.append(SyntaxErr(cur.line, cur.col, cur.lexeme, [EOF]))
                break

            # ── Terminal en la pila ──────────────────────────────────────────
            if not is_nonterminal(top):
                if cur.type == top:
                    stack.pop()
                    idx += 1
                else:
                    # Se esperaba 'top', se encontró otra cosa
                    errors.append(SyntaxErr(cur.line, cur.col, cur.lexeme, [top]))
                    if cur.type == EOF:
                        break
                    # Recuperación: descartar el terminal esperado (inserción implícita)
                    stack.pop()
                continue

            # ── No terminal en la pila ───────────────────────────────────────
            key = (top, cur.type)
            if key in self.table:
                production = self.table[key]
                stack.pop()
                if production != [EPSILON]:
                    for sym in reversed(production):
                        stack.append(sym)
            else:
                expected = self._expected_from_stack(stack)
                errors.append(SyntaxErr(cur.line, cur.col, cur.lexeme, expected))

                if cur.type == EOF:
                    break

                # Recuperación modo pánico
                follow_top = self.follow.get(top, set())
                if cur.type in follow_top:
                    # El token actual puede pertenecer a lo que sigue → descartar A
                    stack.pop()
                else:
                    # Saltar el token inesperado
                    idx += 1

        return errors


# ─── Utilidades de E/S ───────────────────────────────────────────────────────

def read_grammar_interactive() -> str:
    print("Ingrese la gramática (línea vacía para terminar).")
    print("Formato : A -> α | β   (épsilon: eps o ε)")
    print()
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if not line.strip():
            break
        lines.append(line)
    return "\n".join(lines)


def read_input_interactive() -> str:
    try:
        return sys.stdin.read() 
    except EOFError:
        return ""


# ─── Programa principal ───────────────────────────────────────────────────────

def main():
    args = sys.argv[1:]

    default_grammar = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gramatica.txt")

    # ── Resolver qué es gramática y qué es entrada ──────────────────────────
    # 2 args : args[0]=gramática  args[1]=entrada
    # 1 arg  : gramática=auto     args[0]=entrada
    # 0 args : gramática=auto     entrada=interactiva
    if len(args) >= 2:
        grammar_file = args[0]
        input_file   = args[1]
    elif len(args) == 1:
        grammar_file = default_grammar
        input_file   = args[0]
    else:
        grammar_file = default_grammar
        input_file   = None

    # ── Leer gramática ──────────────────────────────────────────────────────
    if os.path.isfile(grammar_file):
        with open(grammar_file, encoding="utf-8") as f:
            grammar_text = f.read()
    else:
        print("=" * 60)
        print("  Analizador Sintáctico Predictivo LL(1)")
        print("=" * 60)
        print()
        grammar_text = read_grammar_interactive()

    if not grammar_text.strip():
        print("No se ingresó gramática.")
        sys.exit(1)

    # ── Construir conjuntos ─────────────────────────────────────────────────
    start, productions = parse_grammar(grammar_text)
    if not productions:
        print("Error: no se pudo parsear la gramática.")
        sys.exit(1)

    first   = compute_first(productions)
    follow  = compute_follow(start, productions, first)
    predict = compute_predict(productions, first, follow)

    # ── Construir tabla ─────────────────────────────────────────────────────
    table, conflicts = build_table(productions, predict)

    if conflicts:
        print("La gramática tiene conflictos LL(1):")
        for c in conflicts:
            print(c)
        sys.exit(1)

    # ── Recolectar terminales ───────────────────────────────────────────────
    terminals: set[str] = set()
    for alts in productions.values():
        for alt in alts:
            for sym in alt:
                if sym not in (EPSILON,) and not is_nonterminal(sym):
                    terminals.add(sym)
    terminals.add(EOF)

    lexer  = Lexer(terminals)
    parser = Parser(table, start, productions, follow, first)

    # ── Leer entrada ────────────────────────────────────────────────────────
    if input_file:
        with open(input_file, encoding="utf-8") as f:
            input_text = f.read()
    else:
        input_text = read_input_interactive()

    # ── Analizar ────────────────────────────────────────────────────────────
    try:
        tokens = lexer.tokenize(input_text)
    except LexerError as e:
        print(e)
        sys.exit(1)

    errors = parser.parse(tokens)

    if not errors:
        print("\nEl analisis sintactico ha finalizado exitosamente.")
    else:
        print()
        print(errors[0])


if __name__ == "__main__":
    main()
