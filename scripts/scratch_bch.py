import galois
import numpy as np

def test_bch():
    # We want a BCH code that fits in n bits, e.g. 511 or 1023 bits
    # BCH code parameters: (n, k, t)
    # n = 2^m - 1. E.g., m=9 -> n=511, m=10 -> n=1023
    n = 1023
    # let's find a BCH code for n=1023 that corrects a decent amount of bits
    # We can correct up to t errors. The more t, the smaller k.
    # Let's say we want to correct up to 20% errors? 200 bits. This might require very small k.
    # Let's see what galois offers:
    try:
        bch = galois.BCH(1023, 513) # try k=513
        print(bch)
        print(f"n: {bch.n}, k: {bch.k}, t: {bch.t}")
        
        # Test encode/decode
        msg = np.random.randint(0, 2, bch.k, dtype=int)
        codeword = bch.encode(msg)
        print(f"Codeword shape: {codeword.shape}")
        
        # Add some errors
        errors = np.zeros(bch.n, dtype=int)
        error_idx = np.random.choice(bch.n, bch.t, replace=False)
        errors[error_idx] = 1
        
        corrupted = codeword ^ errors
        decoded_msg = bch.decode(corrupted)
        
        print(f"Is decoded same as msg? {np.array_equal(msg, decoded_msg)}")
    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    test_bch()
