from automodsim.strategies import next_candidate

def propose_design(request):
    return next_candidate(request, "procedural")
