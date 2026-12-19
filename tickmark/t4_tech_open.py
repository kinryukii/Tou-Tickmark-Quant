"""Public T4 research entry for the earlier first fill, with historical profiles preserved."""
from argparse import ArgumentParser
from . import (t4_tech as original,t4_tech_open_bank as opened,t4_tech_scope as tech,
               t4_tech_inputs as inputs,t4_tech_clock as clock)
from .t4_research_ten_hooks import temporary


def execute(key,theme,phase):
    receipt,spec=inputs.verify(key)
    if (spec['protocol'].get('opening')!=clock.POLICY or theme not in opened.UNIVERSES
        or set(inputs.THEMES)!=set(receipt['groups'])):
        raise ValueError('The new entry cannot execute old clock inputs')
    # Run the existing speed certification before installing any opening-time adapters.
    with temporary(tech,'scoped',opened.provider):
        return original.execute(key,theme,phase)


def main():
    p=ArgumentParser(description='T4 historical XLK execution. Normal earliest fill open+30, no brokerage connection.')
    p.add_argument('binding')
    p.add_argument('theme',choices=opened.UNIVERSES)
    p.add_argument('phase',choices=(*original.PHASES,'prefix'))
    a=p.parse_args()
    execute(a.binding,a.theme,a.phase)


if __name__=='__main__':
    main()
