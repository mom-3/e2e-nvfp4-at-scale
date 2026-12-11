import unittest
from analyze import PANEL, pass8, mismatch, paired, alternative_mate
import chess

class DiscoveryTest(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(len({x['id'] for x in PANEL}),32)
        for p in PANEL:
            b=chess.Board(p['fen'])
            for m in p['line']: b.push_uci(m)
            self.assertEqual(mismatch(p,p['line'][::2]),'exact')
            self.assertEqual(mismatch(p,[]),'short')
            self.assertEqual(mismatch(p,['']),'illegal')
            move=next(m.uci() for m in chess.Board(p['fen']).legal_moves if m.uci()!=p['line'][0])
            self.assertEqual(mismatch(p,[move,'nonsense'])[-1],move)
    def test_alternate_mate(self):
        p=next(x for x in PANEL if x["id"]=="3uUFk")
        self.assertTrue(alternative_mate(mismatch(p,["c3g7"])))
        self.assertFalse(alternative_mate(mismatch(p,["h7g7"])))
    def test_coverage(self):
        self.assertEqual([pass8(i) for i in (0,1,64)],[0,.125,1])
        change=paired([0]*32,[1]*32)
        self.assertEqual(change['paired_bootstrap_95'],[.125,.125])
        self.assertEqual(len(change['newly_observed']),32)

if __name__=='__main__':unittest.main()
