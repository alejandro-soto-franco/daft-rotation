from __future__ import annotations

import math

import daft
import numpy as np
import pytest

from daft_rotation import quat, quat_rotate, quat_to_matrix, rot6d_to_matrix, rotation_geodesic_angle

# Row-major, flattened. Casting a *nested* list of lists directly to
# Tensor[Float64, (3, 3)] fails on this Daft build with
# "Cannot cast List to FixedSizeList because not all elements have sizes: 9"
# (see probe/GROUND-TRUTH.md); Daft's own tests/expressions/test_rotation.py
# flattens matrices the same way before casting to a tensor column.
IDENTITY = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]


def test_geodesic_angle_of_identity_with_itself_is_zero(sess):
    df = daft.from_pydict({"a": [IDENTITY], "b": [IDENTITY]})
    df = df.select(
        df["a"].cast(daft.DataType.tensor(daft.DataType.float64(), (3, 3))),
        df["b"].cast(daft.DataType.tensor(daft.DataType.float64(), (3, 3))),
    )
    out = df.select(rotation_geodesic_angle(df["a"], df["b"])).to_pydict()
    assert out["a"][0] == pytest.approx(0.0, abs=1e-9)


def test_geodesic_angle_recovers_a_quarter_turn(sess):
    quarter = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    df = daft.from_pydict({"a": [quarter], "b": [IDENTITY]})
    df = df.select(
        df["a"].cast(daft.DataType.tensor(daft.DataType.float64(), (3, 3))),
        df["b"].cast(daft.DataType.tensor(daft.DataType.float64(), (3, 3))),
    )
    out = df.select(rotation_geodesic_angle(df["a"], df["b"])).to_pydict()
    assert out["a"][0] == pytest.approx(math.pi / 2, abs=1e-9)


def test_geodesic_angle_is_null_outside_so3(sess):
    junk = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    df = daft.from_pydict({"a": [junk], "b": [IDENTITY]})
    df = df.select(
        df["a"].cast(daft.DataType.tensor(daft.DataType.float64(), (3, 3))),
        df["b"].cast(daft.DataType.tensor(daft.DataType.float64(), (3, 3))),
    )
    out = df.select(rotation_geodesic_angle(df["a"], df["b"])).to_pydict()
    assert out["a"][0] is None


def test_geodesic_angle_broadcasts_a_literal_against_a_trajectory(sess):
    """A length-1 literal must broadcast against a longer column.

    Every other multi-argument function (quat_multiply, quat_rotate) broadcasts
    a length-1 argument against a longer one; rotation_geodesic_angle must too,
    since comparing a trajectory against one reference pose is its natural use.
    """
    quarter = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    mat3 = daft.DataType.tensor(daft.DataType.float64(), (3, 3))
    df = daft.from_pydict({"a": [IDENTITY, quarter]})
    df = df.select(df["a"].cast(mat3))
    identity_lit = daft.lit(IDENTITY).cast(mat3)

    out = df.select(rotation_geodesic_angle(df["a"], identity_lit)).to_pydict()

    # Each row's angle against the identity is that row's own rotation angle:
    # the identity row is 0, the quarter turn is pi/2.
    assert out["a"] == pytest.approx([0.0, math.pi / 2], abs=1e-9)


I_XYZW = [0.0, 0.0, 0.0, 1.0]
MAT3 = daft.DataType.tensor(daft.DataType.float64(), (3, 3))


def test_matrix_outputs_are_real_tensors(sess):
    """The output must be Tensor[Float64, [3,3]], not a flat list of 9.

    Only the arrow.fixed_shape_tensor extension tag makes it so; storage
    alone yields FixedSizeList[Float64, 9]. Without the tag this passes
    every numeric test while silently returning the wrong type, so assert
    the dtype directly.
    """
    df = daft.from_pydict({"r": [[2.0, 0.0, 0.0, 1.0, 3.0, 0.0]]})
    df = df.select(df["r"].cast(daft.DataType.fixed_size_list(daft.DataType.float64(), 6)))
    assert df.select(rot6d_to_matrix(df["r"])).schema()["r"].dtype == MAT3


def test_rot6d_to_matrix_orthonormalises(sess):
    df = daft.from_pydict({"r": [[2.0, 0.0, 0.0, 1.0, 3.0, 0.0]]})
    df = df.select(df["r"].cast(daft.DataType.fixed_size_list(daft.DataType.float64(), 6)))
    out = df.select(rot6d_to_matrix(df["r"])).to_pydict()
    m = out["r"][0].tolist()
    assert m[0] == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)


def test_rot6d_to_matrix_rejects_parallel_vectors(sess):
    df = daft.from_pydict({"r": [[1.0, 0.0, 0.0, 2.0, 0.0, 0.0]]})
    df = df.select(df["r"].cast(daft.DataType.fixed_size_list(daft.DataType.float64(), 6)))
    out = df.select(rot6d_to_matrix(df["r"])).to_pydict()
    assert out["r"][0] is None


def test_quat_to_matrix_of_identity_is_the_identity(sess):
    df = daft.from_pydict({"q": [I_XYZW]})
    df = df.select(df["q"].cast(daft.DataType.fixed_size_list(daft.DataType.float64(), 4)))
    df = df.select(quat(df["q"], "xyzw"))
    out = df.select(quat_to_matrix(df["q"])).to_pydict()
    # pytest.approx rejects a nested plain-list actual/expected pair outright
    # ("does not support nested data structures"); wrapping the expected value
    # in a numpy array routes the comparison through its numpy path instead,
    # which does handle 2D arrays, without changing what is being asserted.
    assert out["q"][0].tolist() == pytest.approx(
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), abs=1e-9
    )


def test_quat_rotate_preserves_norm(sess):
    quarter_z = [0.0, 0.0, 0.7071067811865476, 0.7071067811865476]
    df = daft.from_pydict({"q": [quarter_z], "v": [[1.0, 0.0, 0.0]]})
    df = df.select(
        df["q"].cast(daft.DataType.fixed_size_list(daft.DataType.float64(), 4)),
        df["v"].cast(daft.DataType.fixed_size_list(daft.DataType.float64(), 3)),
    )
    df = df.select(quat(df["q"], "xyzw"), df["v"])
    out = df.select(quat_rotate(df["q"], df["v"])).to_pydict()
    # A quarter turn about z sends x to y.
    assert out["q"][0] == pytest.approx([0.0, 1.0, 0.0], abs=1e-9)


def test_quat_rotate_needs_an_order_for_a_plain_column(sess):
    df = daft.from_pydict({"q": [I_XYZW], "v": [[1.0, 0.0, 0.0]]})
    df = df.select(
        df["q"].cast(daft.DataType.fixed_size_list(daft.DataType.float64(), 4)),
        df["v"].cast(daft.DataType.fixed_size_list(daft.DataType.float64(), 3)),
    )
    with pytest.raises(Exception, match="infer_quat_order"):
        df.select(quat_rotate(df["q"], df["v"])).collect()


def test_scale_invariant_and_degenerate_extreme_frames(sess):
    q = [[1e-300]*4, [1e300]*4, [-1e300]*4]
    f = daft.from_pydict({"q": q}).select(daft.col("q").cast(daft.DataType.fixed_size_list(daft.DataType.float64(), 4)))
    f = f.select(quat(f["q"], "wxyz"))
    out = f.select(quat_to_matrix(f["q"])).to_pydict()["q"]
    for m in out:
        assert np.array_equal(np.asarray(m), np.asarray(out[0]))
    rows = [[1.,1.,1.,1.,1.,1.], [1e300,1e300,0.,0.,1e300,1e300], [1.,0.,0.,1.,1e-18,0.]]
    r = daft.from_pydict({"r":rows}).select(daft.col("r").cast(daft.DataType.fixed_size_list(daft.DataType.float64(),6)))
    values=r.select(rot6d_to_matrix(r["r"])).to_pydict()["r"]
    assert values[0] is None and values[2] is None
    m=np.asarray(values[1])
    assert np.allclose(m.T@m,np.eye(3),atol=1e-14) and abs(np.linalg.det(m)-1)<1e-14


def test_geodesic_resolves_nanoradian(sess):
    theta=1e-12
    c,s=math.cos(theta),math.sin(theta)
    q=daft.from_pydict({"a":[[c,-s,0,s,c,0,0,0,1]],"b":[IDENTITY]})
    q=q.select(q["a"].cast(MAT3),q["b"].cast(MAT3))
    out=q.select(rotation_geodesic_angle(q["a"],q["b"])).to_pydict()["a"][0]
    assert out == pytest.approx(theta,rel=1e-12,abs=1e-24)


def test_near_parallel_nonaxis_frame_conditioning(sess):
    rng = np.random.default_rng(314159)
    a = rng.normal(size=(4000,3))
    b = a + 1e-13*rng.normal(size=(4000,3))
    well = a + 1e-5*rng.normal(size=(4000,3))
    rows = np.concatenate((np.column_stack((a,b)), np.column_stack((a,well))))
    frame = daft.from_pydict({"r": rows.tolist()})
    frame = frame.select(frame["r"].cast(daft.DataType.fixed_size_list(daft.DataType.float64(),6)))
    out=frame.select(rot6d_to_matrix(frame["r"])).to_pydict()["r"]
    assert all(m is None for m in out[:4000])
    admitted=0
    for matrix in out[4000:]:
        if matrix is None:
            continue
        admitted+=1
        m=np.asarray(matrix)
        assert np.max(np.abs(m.T @ m-np.eye(3)))<2e-15
        assert abs(np.linalg.det(m)-1)<2e-15
    assert admitted>=3990
