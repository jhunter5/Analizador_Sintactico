"""
Calcula conjuntos FIRST, FOLLOW y PREDICT para una gramática LL(1).

Formato de entrada:
    - Símbolo épsilon: 'ε' o 'eps'
    - Fin de cadena: '$'
    - No terminales: deben empezar con mayúscula
    - Terminales: todo lo demás

Ejemplo de gramática:
    E -> T E'
    E' -> + T E' | ε
    T -> F T'
    T' -> * F T' | ε
    F -> ( E ) | id
"""

from collections import defaultdict

EPSILON = 'ε'
EOF = '$'

# Cabezas de producción definidas en la gramática actual.
# Se puebla en parse_grammar y permite que is_nonterminal distinga palabras
# reservadas con mayúscula (Numero, Booleano…) de no-terminales reales.
_known_nts: set[str] = set()


def is_nonterminal(sym: str) -> bool:
    if _known_nts:
        return sym in _known_nts
    # Fallback antes de que parse_grammar haya sido llamado
    return bool(sym) and sym[0].isupper() and sym not in (EPSILON, EOF)


def parse_grammar(text: str) -> tuple[str, dict[str, list[list[str]]]]:
    """Parsea la gramática desde texto y retorna (símbolo inicial, producciones)."""
    global _known_nts
    productions: dict[str, list[list[str]]] = defaultdict(list)
    start = None

    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        head, _, body = line.partition('->')
        head = head.strip()
        if start is None:
            start = head
        for alt in body.split(' | '):
            symbols = alt.strip().split()
            if not symbols:          # saltar alternativas vacías (líneas sin ->)
                continue
            # Normalizar épsilon
            symbols = [EPSILON if s in ('eps', 'ε', 'epsilon') else s for s in symbols]
            productions[head].append(symbols)

    _known_nts = set(productions.keys())
    return start, dict(productions)


def compute_first(productions: dict[str, list[list[str]]]) -> dict[str, set[str]]:
    first: dict[str, set[str]] = defaultdict(set)

    def first_of(sym: str) -> set[str]:
        if sym == EPSILON:
            return {EPSILON}
        if not is_nonterminal(sym):
            return {sym}
        return first[sym]

    changed = True
    while changed:
        changed = False
        for head, alts in productions.items():
            for alt in alts:
                # FIRST de una secuencia de símbolos
                i = 0
                while i < len(alt):
                    fi = first_of(alt[i])
                    before = len(first[head])
                    first[head].update(fi - {EPSILON})
                    if EPSILON in fi:
                        i += 1
                    else:
                        break
                else:
                    first[head].add(EPSILON)
                if len(first[head]) != before:
                    changed = True

    return dict(first)


def first_of_sequence(seq: list[str], first: dict[str, set[str]]) -> set[str]:
    """FIRST de una secuencia de símbolos."""
    result: set[str] = set()
    for sym in seq:
        if sym == EPSILON:
            result.add(EPSILON)
            break
        fi = first.get(sym, {sym}) if is_nonterminal(sym) else {sym}
        result.update(fi - {EPSILON})
        if EPSILON not in fi:
            break
    else:
        result.add(EPSILON)
    return result


def compute_follow(
    start: str,
    productions: dict[str, list[list[str]]],
    first: dict[str, set[str]],
) -> dict[str, set[str]]:
    follow: dict[str, set[str]] = defaultdict(set)
    follow[start].add(EOF)

    changed = True
    while changed:
        changed = False
        for head, alts in productions.items():
            for alt in alts:
                for i, sym in enumerate(alt):
                    if not is_nonterminal(sym):
                        continue
                    beta = alt[i + 1:]
                    first_beta = first_of_sequence(beta, first) if beta else {EPSILON}
                    before = len(follow[sym])
                    follow[sym].update(first_beta - {EPSILON})
                    if EPSILON in first_beta:
                        follow[sym].update(follow[head])
                    if len(follow[sym]) != before:
                        changed = True

    return dict(follow)


def compute_predict(
    productions: dict[str, list[list[str]]],
    first: dict[str, set[str]],
    follow: dict[str, set[str]],
) -> dict[tuple[str, int], set[str]]:
    """Retorna {(head, índice_alternativa): conjunto_predicción}."""
    predict: dict[tuple[str, int], set[str]] = {}

    for head, alts in productions.items():
        for idx, alt in enumerate(alts):
            first_alpha = first_of_sequence(alt, first)
            pred = first_alpha - {EPSILON}
            if EPSILON in first_alpha:
                pred.update(follow.get(head, set()))
            predict[(head, idx)] = pred

    return predict


def format_set(s: set[str]) -> str:
    return '{ ' + ', '.join(sorted(s)) + ' }'


def main():
    import sys

    print("=" * 60)
    print("  Calculador de FIRST, FOLLOW y PREDICT para gramáticas LL(1)")
    print("=" * 60)
    print()

    # Modo archivo: python3 ll1_sets.py gramatica.txt
    if len(sys.argv) >= 2:
        with open(sys.argv[1], encoding='utf-8') as f:
            grammar_text = f.read()
    else:
        print("Ingrese la gramática (línea vacía para terminar).")
        print("Formato:  A -> B C | d | ε")
        print("Épsilon:  ε  o  eps")
        print()
        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if line.strip() == '':
                break
            lines.append(line)
        if not lines:
            print("No se ingresó ninguna gramática.")
            return
        grammar_text = '\n'.join(lines)
    start, productions = parse_grammar(grammar_text)

    if not productions:
        print("No se pudo parsear la gramática.")
        return

    # Todos los no terminales (incluyendo los que solo aparecen en cuerpos)
    all_nts = set(productions.keys())

    first = compute_first(productions)
    follow = compute_follow(start, productions, first)
    predict = compute_predict(productions, first, follow)

    # ── FIRST ────────────────────────────────────────────────
    print("\n── CONJUNTOS FIRST ──────────────────────────────────────")
    for nt in sorted(all_nts):
        print(f"  FIRST({nt}) = {format_set(first.get(nt, set()))}")

    # ── FOLLOW ───────────────────────────────────────────────
    print("\n── CONJUNTOS FOLLOW ─────────────────────────────────────")
    for nt in sorted(all_nts):
        print(f"  FOLLOW({nt}) = {format_set(follow.get(nt, set()))}")

    # ── PREDICT ──────────────────────────────────────────────
    print("\n── CONJUNTOS PREDICT (de cada producción) ───────────────")
    for head, alts in productions.items():
        for idx, alt in enumerate(alts):
            alt_str = ' '.join(alt)
            pred = predict.get((head, idx), set())
            print(f"  PREDICT({head} -> {alt_str}) = {format_set(pred)}")

    # ── Verificar LL(1) ──────────────────────────────────────
    print("\n── VERIFICACIÓN LL(1) ───────────────────────────────────")
    is_ll1 = True
    for head, alts in productions.items():
        psets = [predict[(head, i)] for i in range(len(alts))]
        for i in range(len(psets)):
            for j in range(i + 1, len(psets)):
                if psets[i] & psets[j]:
                    conflict = psets[i] & psets[j]
                    print(f"  CONFLICTO en {head}: alternativas {i+1} y {j+1} "
                          f"comparten {format_set(conflict)}")
                    is_ll1 = False
    if is_ll1:
        print("  La gramática ES LL(1). ✓")
    else:
        print("  La gramática NO es LL(1).")

    print()


if __name__ == '__main__':
    main()
