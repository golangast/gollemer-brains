package brain

import (
	"math"
	"testing"
)

// Epoch 9's measured per-job losses: chat/file high,
// point/gist/slots low. Weights must move that way,
// damped, capped, and renormalized.
func TestJobSamplerUpdateDirection(t *testing.T) {
	s := newJobSampler(1, 1)
	losses := map[string]float64{
		"chattask": 0.873, "filetask": 0.537, "gisttask": 0.296,
		"nexttask": 0.283, "pointtask": 0.284, "sametask": 0.245,
		"slotstask": 0.223,
	}
	rows := map[string]int{
		"chattask": 6764, "filetask": 10629, "gisttask": 4963,
		"nexttask": 3934, "pointtask": 5349, "sametask": 1190,
		"slotstask": 17349,
	}
	s.update(losses, rows)
	if s.weight("chattask") <= 1 || s.weight("filetask") <= 1 {
		t.Errorf("high-loss jobs should upweight: %s", s.summary())
	}
	if s.weight("pointtask") >= 1 || s.weight("slotstask") >= 1 {
		t.Errorf("learned jobs should downweight: %s", s.summary())
	}
	// EMA damping: chat target is 0.873/0.392 = 2.23, one
	// epoch moves 30% of the way: ~1.37, not 2.23.
	if s.weight("chattask") > 1.45 {
		t.Errorf("chat weight jumped too far in one epoch: %v", s.weight("chattask"))
	}
	// Repeated updates converge inside caps.
	for i := 0; i < 50; i++ {
		s.update(losses, rows)
	}
	for job, w := range s.weights {
		if w < jobWeightMin || w > jobWeightMax {
			t.Errorf("%s weight %v outside caps", job, w)
		}
	}
	if s.weight("chattask") <= s.weight("filetask") ||
		s.weight("filetask") <= s.weight("pointtask") {
		t.Errorf("weight order should follow loss order: %s", s.summary())
	}
	// Row-weighted mean stays near 1.
	sum, tot := 0.0, 0
	for job, r := range rows {
		sum += s.weight(job) * float64(r)
		tot += r
	}
	if math.Abs(sum/float64(tot)-1) > 0.05 {
		t.Errorf("row-weighted mean weight %v, want ~1", sum/float64(tot))
	}
}

func TestJobSamplerCapsExtremeLoss(t *testing.T) {
	s := newJobSampler(2, 1)
	losses := map[string]float64{"a": 100, "b": 0.001}
	rows := map[string]int{"a": 10, "b": 10}
	for i := 0; i < 50; i++ {
		s.update(losses, rows)
	}
	if s.weight("a") > jobWeightMax || s.weight("b") < jobWeightMin {
		t.Errorf("caps violated: %s", s.summary())
	}
}

func TestJobSamplerDrawProportions(t *testing.T) {
	enc := make([]encodedPair, 0, 200)
	for i := 0; i < 100; i++ {
		enc = append(enc, encodedPair{job: "filetask", input: []int{1}})
		enc = append(enc, encodedPair{job: "pointtask", input: []int{1, 2}})
	}
	s := newJobSampler(1, 42)
	s.weights["filetask"] = 2
	s.weights["pointtask"] = 0.5
	out := s.draw(enc)
	if len(out) != len(enc) {
		t.Fatalf("draw size %d, want %d", len(out), len(enc))
	}
	files := 0
	for i, p := range out {
		if p.job == "filetask" {
			files++
		}
		if i > 0 && len(out[i-1].input) > len(p.input) {
			t.Fatal("draw not length-sorted for the batcher")
		}
	}
	// Expected share 2/(2+0.5) = 80% of 200 = 160.
	if files < 135 || files > 185 {
		t.Errorf("filetask drawn %d/200, want ~160", files)
	}
	// Deterministic for a fixed seed.
	s2 := newJobSampler(1, 42)
	s2.weights["filetask"] = 2
	s2.weights["pointtask"] = 0.5
	out2 := s2.draw(enc)
	for i := range out {
		if out[i].job != out2[i].job {
			t.Fatal("same seed, different draw")
		}
	}
}

func TestJobSamplerBadLossIgnored(t *testing.T) {
	s := newJobSampler(1, 1)
	s.update(map[string]float64{"a": math.NaN()}, map[string]int{"a": 5})
	if s.weight("a") != 1 {
		t.Errorf("NaN loss changed weight: %v", s.weight("a"))
	}
	s.update(nil, nil)
}
