"""Planted geometry and text alignment test metrics without downloading a model."""
from dataclasses import replace
import numpy as np
import pytest
from music_genome.analysis.foundation import metrics, language
from music_genome.analysis.foundation import experiments
from music_genome.analysis.foundation import semantic


def test_neighbours_exclude_self_and_probe_excludes_artist(tracks):
    labels = ["Rock"] * 10 + ["Jazz"] * 10
    catalog = [replace(t, genre_tags=(g,), artist=f"artist_{i // 2}") for i, (t,g) in enumerate(zip(tracks,labels))]
    matrix = np.eye(2)[[0]*10+[1]*10].astype(np.float32)
    result, neighbours = metrics.neighbourhoods(matrix, catalog, k=3)
    assert all(i not in rows for i, rows in enumerate(neighbours))
    assert result["macro_precision"] == 1
    assert result["different_artist_precision"] == 1
    probe = metrics.artist_probe(matrix, catalog)
    assert probe["artist_overlap"] == 0
    assert probe["balanced_accuracy"] == 1
    assert metrics.geometry(matrix)["max_norm_error"] == 0


def test_language_uses_same_space_and_reports_prompt_directions(tracks):
    catalog = [replace(t, genre_tags=(("Rock" if i < 10 else "Jazz"),)) for i,t in enumerate(tracks)]
    matrix = np.eye(2)[[0]*10+[1]*10].astype(np.float32)
    class Encoder:
        def encode_text(self, text):
            return np.array([1.,0.]) if "Rock" in text else np.array([0.,1.])
    result = language.analyse(matrix, catalog, Encoder())
    assert result["balanced_accuracy"] == result["macro_f1"] == 1
    assert len(result["templates"]) == 3
    assert all(row["precision_at_10"] == 1 for row in result["text_retrieval"])
    assert sum(map(sum,result["confusion"])) == len(tracks)


def test_bridge_preserves_waypoints_without_reusing_songs():
    angles=np.linspace(0,np.pi/2,20)
    matrix=np.stack([np.cos(angles),np.sin(angles)],axis=1)
    rows,curve=experiments.bridge(matrix,[0,10,19],steps=4)
    assert rows[0]==0 and rows[3]==10 and rows[-1]==19
    assert len(rows)==len(set(rows))==7
    assert np.all(np.asarray(curve['Fit to interpolated target'])>.9)
    np.testing.assert_allclose(np.linalg.norm(experiments.interpolate(matrix[0],matrix[-1]),axis=1),1)
    with pytest.raises(ValueError,match='Opposite'):
        experiments.interpolate(np.array([1.,0]),np.array([-1.,0]),3)


def test_semantic_direction_and_montage_do_not_generate_or_change_sources(tracks):
    import io
    import soundfile as sf
    from music_genome.dataset import file_hash
    original=[file_hash(t.audio_path) for t in tracks[:2]]
    audio=experiments.montage(tracks[:2],seconds=1,fade=.25,rate=8000)
    wave,rate=sf.read(io.BytesIO(audio))
    assert rate==8000 and len(wave)==14000 and np.isfinite(wave).all()
    assert original==[file_hash(t.audio_path) for t in tracks[:2]]
    a,b=np.eye(2)
    np.testing.assert_allclose(experiments.steer(a,a,b,0),a)
    assert experiments.steer(a,a,b,1)@b > a@b


def test_random_control_preserves_endpoints_and_is_repeatable():
    first=experiments.random_bridge(50,3,44,9,seed=42)
    assert first==experiments.random_bridge(50,3,44,9,seed=42)
    assert first[0]==3 and first[-1]==44 and len(set(first))==9
    assert first!=experiments.random_bridge(50,3,44,9,seed=43)


def test_timeline_matches_crossfade_samples_and_short_track_fades(tracks):
    import io
    import soundfile as sf
    audio,timeline=experiments.montage_with_timeline(tracks[:3],seconds=1,fade=.25,rate=8000)
    assert [r['start'] for r in timeline]==[0,.75,1.5]
    assert [r['end'] for r in timeline]==[1,1.75,2.5]
    assert timeline[0]['fade_out']==timeline[1]['fade_in']==.25
    assert sf.info(io.BytesIO(audio)).duration==timeline[-1]['end']
    audio,timeline=experiments.montage_with_timeline(tracks[:3],seconds=.2,fade=.5,rate=8000)
    assert timeline[1]['fade_in']==timeline[1]['fade_out']==.1
    assert timeline[-1]['end']==pytest.approx(sf.info(io.BytesIO(audio)).duration)


def test_every_steering_contrast_reverses_the_same_text_pair():
    assert len(semantic.CONTRASTS)>=16
    for name in semantic.CONTRASTS:
        a,b=semantic.direction_prompts(name)
        assert a!=b
        assert semantic.direction_prompts(name,reverse=True)==(b,a)
    audio=np.array([1.,0.,0.])
    a,b=np.array([0.,1.,0.]),np.array([0.,0.,1.])
    forward=experiments.steer(audio,a,b,.5)
    reverse=experiments.steer(audio,b,a,.5)
    assert forward@(b-a)>0 and reverse@(b-a)<0


def test_random_route_scores_use_the_same_intermediate_targets():
    angles=np.linspace(0,np.pi/2,20)
    matrix=np.stack([np.cos(angles),np.sin(angles)],axis=1)
    targets=experiments.path_targets(matrix,[0,10,19],steps=4)
    rows=experiments.random_bridge(20,0,19,len(targets),seed=42)
    scores=experiments.route_scores(matrix,rows,targets,0,19)
    expected=[float(matrix[row]@target) for row,target in zip(rows,targets)]
    np.testing.assert_allclose(scores['Fit to interpolated target'],expected)
    assert scores['Fit to interpolated target'][0]==pytest.approx(1)
    assert scores['Fit to interpolated target'][-1]==pytest.approx(1)
    with pytest.raises(ValueError,match='equal lengths'):
        experiments.route_scores(matrix,rows[:-1],targets,0,19)
