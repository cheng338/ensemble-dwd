"""Named pixels reach sklearn pipelines with their exact text and order."""
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline

from ensemble_dwd import EnsembleKernelDWD

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from mnist_preprocessing import UnitPixelScaler

pd = pytest.importorskip('pandas')
pytestmark = pytest.mark.filterwarnings('error:.*feature names.*:UserWarning')


@pytest.mark.parametrize('output', ['default', 'pandas'])
def test_named_scaler_and_real_pipeline_reject_reordered_pixels(output):
    values = np.array([[0, 255], [32, 196], [196, 32], [255, 0]], dtype=np.uint8)
    y = np.array([-1, -1, 1, 1])
    names = pd.Index([np.str_('pixel'), np.str_('pixel\0')], dtype=object)
    train = pd.DataFrame(values, columns=names, index=[4, 3, 9, 1])
    scale = UnitPixelScaler(input_range='0-255').set_output(transform=output)
    model = make_pipeline(scale, EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1.,
                          stopping='fixed', max_iter=4, random_state=8)).fit(train, y)
    query = train.set_axis(pd.Index(['pixel', 'pixel\0'], dtype=object), axis=1).iloc[::-1]
    result = scale.transform(query)
    np.testing.assert_array_equal(result, values[::-1].astype(float) / 255.)
    assert scale.get_feature_names_out().tolist() == ['pixel', 'pixel\0']
    assert all(type(name) is str for name in scale.feature_names_in_)
    if output == 'pandas':
        assert result.index.equals(query.index) and result.columns.equals(query.columns)
    else:
        assert type(result) is np.ndarray and result.flags.c_contiguous and result.flags.owndata
    np.testing.assert_array_equal(model.predict(query), y[::-1])
    for method in (scale.transform, model.predict):
        with pytest.raises(ValueError, match='same order'):
            method(query.iloc[:, ::-1])
        with pytest.raises(ValueError, match='feature names'):
            method(query.rename(columns={'pixel': 'other'}))
    with pytest.warns(UserWarning, match='does not have valid feature names') as emitted:
        np.testing.assert_array_equal(model.predict(values), y)
    assert len(emitted) == 1
    assert tuple(map(type, train.columns)) == (np.str_, np.str_)


def test_caller_owned_names_refits_and_legacy_positional_state():
    names = np.array(['left', 'right'], dtype=object)
    frame = pd.DataFrame([[0., 1.]], columns=pd.Index(names, copy=False, dtype=object))
    scale = UnitPixelScaler(input_range='0-1').fit(frame)
    names[:] = ['right', 'left']
    assert scale.feature_names_in_.tolist() == ['left', 'right']
    renamed = frame.set_axis(pd.Index(['one', np.str_('two')], dtype=object), axis=1)
    scale.fit(renamed)
    restored = pickle.loads(pickle.dumps(scale))
    assert restored.feature_names_in_.tolist() == ['one', 'two']
    with pytest.raises(ValueError, match='feature names'):
        restored.transform(frame)

    for columns in ([10, 20], pd.MultiIndex.from_tuples([('a', 1), ('a', 2)])):
        positional = frame.set_axis(columns, axis=1)
        scale.fit(positional)
        assert not hasattr(scale, 'feature_names_in_')
        np.testing.assert_array_equal(scale.transform(positional.iloc[:, ::-1]), [[1., 0.]])
        # Previous pickles fitted without names have the same positional state.
        legacy = pickle.loads(pickle.dumps(scale))
        with pytest.warns(UserWarning, match='X has feature names') as emitted:
            np.testing.assert_array_equal(legacy.transform(renamed), [[0., 1.]])
        assert len(emitted) == 1
    scale.fit(renamed)
    with pytest.raises(TypeError, match='(feature|column) names'):
        scale.fit(frame.set_axis(pd.Index([np.str_('one'), 1], dtype=object), axis=1))
    assert not hasattr(scale, 'feature_names_in_')
    with pytest.raises(NotFittedError):
        scale.transform(renamed)


def test_column_checks_precede_conversion_and_keep_subclass_values():
    class Pixels(pd.DataFrame):
        def __array__(self, dtype=None, **kwargs):
            return 2 * super().__array__(dtype=dtype, **kwargs)

    class Unreadable(Pixels):
        def __array__(self, *args, **kwargs):
            raise AssertionError('Reordered pixels reached numerical conversion')

    class ExtraPixel(Pixels):
        def __array__(self, dtype=None, **kwargs):
            values = super().__array__(dtype=dtype, **kwargs)
            return values.repeat(2, axis=1)

    names = pd.Index(['one', np.str_('two')], dtype=object)
    pixels = Pixels([[1, 2]], columns=names)
    scale = UnitPixelScaler(input_range='0-255')
    np.testing.assert_array_equal(scale.fit_transform(pixels), np.array([[2., 4.]]) / 255.)
    with pytest.raises(ValueError, match='same order'):
        scale.transform(Unreadable([[0, 0]], columns=names[::-1]))
    for method in (scale.transform, scale.fit):
        with pytest.raises(ValueError, match='width'):
            method(ExtraPixel([[1, 2]], columns=names))
    assert not hasattr(scale, 'feature_names_in_')
    with pytest.raises(NotFittedError):
        scale.transform(pixels)
