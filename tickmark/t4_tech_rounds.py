"""Extend the finite stock worker's method allow-list. Enrollment alone never selects a step."""
from argparse import ArgumentParser

PRIOR=tuple(range(18,28))
ADDITIONAL=(28,29,30,31,32)
SUPPORTED=PRIOR+ADDITIONAL


def register():
    # The original measurement and effort sources are versioned in every earlier receipt.
    # Only grow the set of steps they may look up. The original dispatcher checks approvals,
    # ordered prefixes, method names, frozen trial identities and module hashes on every run.
    from . import t4_tech_compute as compute
    if compute.BUDGET not in (PRIOR,SUPPORTED):
        raise ValueError('Unrecognized T4 measurement generation')
    compute.BUDGET=SUPPORTED


def main():
    register()
    from . import t4_tech_compute as compute,t4_tech_effort as gate
    parser=ArgumentParser(description=__doc__)
    action=parser.add_subparsers(dest='task',required=True)
    probe=action.add_parser('measure')
    probe.add_argument('keys',nargs=4)
    probe.add_argument('subject')
    probe.add_argument('method',choices=compute.train.group.FAMILIES)
    probe.add_argument('--steps',type=int,nargs='+',choices=SUPPORTED,default=[])
    probe.add_argument('--profile',action='store_true')
    choose=action.add_parser('assess')
    choose.add_argument('step',type=int,choices=ADDITIONAL)
    for k in ('before','after','original'):
        choose.add_argument('--'+k,type=int,nargs='+',required=k!='original',default=[])
    args=parser.parse_args()
    if args.task=='measure':
        compute.measure(args.keys,args.subject,args.method,args.steps,args.profile)
    else:
        gate.execute(args.step,args.before,args.after,args.original)


if __name__=='__main__':
    main()
