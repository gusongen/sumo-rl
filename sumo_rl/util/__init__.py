def index2state(index, n=None):
    """Convert index to state."""
    if n is None:
        return [int(i) for i in bin(index)[2:]]
    else:
        return [int(i) for i in bin(index)[2:].zfill(n)]

def state2index(state):
    """Convert state to index."""
    return int(''.join(str(i) for i in state), 2)
