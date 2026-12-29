"""Seen-only V9 training with a controlled EMA consistency extension.

No query/test arrays or labels are accepted. Baseline loss, batch construction,
architecture and stopping rule follow the hash-matched legacy implementation.
"""
import gc
import time
import numpy as np
import pandas as pd
import tensorflow as tf
import legacy_v9 as old


def predict_batched(model, x, batch_size=256):
    parts = [model(x[i:i+batch_size], training=False).numpy()
             for i in range(0, len(x), batch_size)]
    return np.concatenate(parts)


class Predictor:
    def __init__(self, model):
        self.model = model

    def predict(self, x, batch_size=256, verbose=0):
        return predict_batched(self.model, x, batch_size)


def ema_update(teacher, student, decay):
    # EMA learned parameters. Copy BN running statistics to avoid double lag.
    for dst, src in zip(teacher.weights, student.weights):
        if src.trainable:
            dst.assign(decay * dst + (1.0-decay) * src)
        else:
            dst.assign(src)


def consistency_loss(student_semantics, teacher_semantics):
    target = tf.stop_gradient(teacher_semantics)
    return tf.reduce_mean(old.semantic_cosine_loss(target, student_semantics))


def fit_seen(x_train, y_train, x_val, y_val, seen, seen_prototypes,
             seed, arm, settings, variant='baseline', epoch_callback=None):
    """Only seen prototypes are allowed; class IDs remain the original IDs."""
    if variant not in ('baseline', 'consistency'):
        raise ValueError('Unknown training variant')
    if set(seen_prototypes) != set(seen):
        raise ValueError('Training accepts exactly the seen descriptors')
    if set(np.unique(y_train)) != set(seen) or set(np.unique(y_val)) != set(seen):
        raise ValueError('Train/validation labels must be seen classes only')
    if variant == 'consistency' and arm != 'SMOTE_NoDB':
        raise ValueError('Consistency is predeclared only for SMOTE_NoDB')
    for a in (x_train, x_val):
        if not np.isfinite(a).all():
            raise ValueError('Nonfinite training input')
    old.require_tensorflow()
    tf.keras.backend.clear_session()
    gc.collect()
    old.seed_everything(seed)
    split = dict(X_original=x_train, y_original=y_train)
    arm_settings = old.NEURAL_ARMS[arm]
    x_fit, y_fit, smote_audit = old.make_training_fit_data(split, seed, arm_settings['use_smote'])
    y_fit_encoded = old.encode_labels(y_fit, seen)
    y_val_encoded = old.encode_labels(y_val, seen)
    model, _, _ = old.build_sdbt(x_fit.shape[1], len(seen), len(seen_prototypes[seen[0]]))
    # All arms use this same construction order; matched initialization is logged.
    teacher = tf.keras.models.clone_model(model)
    teacher.set_weights(model.get_weights())
    initial = [w.copy() for w in model.get_weights()]
    optimizer = tf.keras.optimizers.Adam(settings['learning_rate'])
    ce = tf.keras.losses.SparseCategoricalCrossentropy(reduction='none')
    augmenter = None
    if arm_settings['use_density']:
        augmenter = old.OriginalTrainingDensityAugmenter(
            settings['density_k'], settings['density_percentile'], settings['feature_fraction']
        ).fit(x_train, y_train)
    dataset = tf.data.Dataset.from_tensor_slices((x_fit, y_fit, y_fit_encoded))
    dataset = dataset.shuffle(len(x_fit), seed=seed, reshuffle_each_iteration=True).batch(settings['batch_size'])
    options = tf.data.Options()
    options.experimental_deterministic = True
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    dataset = dataset.with_options(options)
    rng = np.random.default_rng(seed+20000)
    lookup = {int(k):np.asarray(v, np.float32) for k,v in seen_prototypes.items()}
    val_targets = np.vstack([lookup[int(c)] for c in y_val])
    best_loss = np.inf
    best_student = best_teacher = None
    best_epoch = 0
    early_wait = lr_wait = 0
    history = []
    start = time.perf_counter()

    @tf.function(reduce_retracing=True)
    def train_step(x, labels, targets, coefficient):
        teacher_sem = tf.stop_gradient(teacher(x, training=False)[1])
        with tf.GradientTape() as tape:
            cls, sem = model(x, training=True)
            lcls = tf.reduce_mean(ce(labels, cls))
            lsem = tf.reduce_mean(old.semantic_cosine_loss(targets, sem))
            lcons = consistency_loss(sem, teacher_sem)
            loss = lcls + settings['semantic_loss_weight']*lsem + coefficient*lcons
            if model.losses:
                loss += tf.add_n(model.losses)
            tf.debugging.assert_all_finite(loss, 'ISSUE: nonfinite training loss')
        grads = tape.gradient(loss, model.trainable_variables)
        for g in grads:
            tf.debugging.assert_all_finite(g, 'ISSUE: nonfinite gradient')
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        ema_update(teacher, model, settings['ema_decay'])
        correct = tf.reduce_sum(tf.cast(tf.argmax(cls,axis=1,output_type=tf.int64)==labels,tf.int32))
        return loss,lcls,lsem,lcons,correct

    for epoch in range(int(settings['max_epochs'])):
        coefficient = (settings['consistency_weight']*min((epoch+1)/settings['consistency_ramp_epochs'],1.0)
                       if variant=='consistency' else 0.0)
        losses = []; correct = total = 0
        for xb, yg, ye in dataset:
            xn = xb.numpy(); yn = yg.numpy(); en = ye.numpy()
            xa = augmenter.transform(xn, yn, rng) if augmenter is not None else xn.copy()
            xx = np.concatenate([xn,xa])
            yy = np.concatenate([en,en])
            targets = np.vstack([lookup[int(c)] for c in np.concatenate([yn,yn])])
            v = train_step(tf.convert_to_tensor(xx,tf.float32),tf.convert_to_tensor(yy,tf.int64),
                           tf.convert_to_tensor(targets,tf.float32),tf.constant(coefficient,tf.float32))
            losses.append([float(t.numpy()) for t in v[:4]])
            correct += int(v[4].numpy()); total += len(yy)
        vcls,vsem = model(x_val, training=False)
        validation = tf.reduce_mean(ce(y_val_encoded,vcls)) + settings['semantic_loss_weight']*tf.reduce_mean(old.semantic_cosine_loss(val_targets,vsem))
        if model.losses:
            validation += tf.add_n(model.losses)
        val_loss = float(validation.numpy())
        if not np.isfinite(val_loss):
            raise RuntimeError('ISSUE: nonfinite seen-validation loss')
        means = np.mean(losses,axis=0)
        current_lr = float(optimizer.learning_rate.numpy())
        history.append(dict(epoch=epoch+1,train_loss=float(means[0]),train_class_loss=float(means[1]),
                            train_semantic_loss=float(means[2]),train_consistency_loss=float(means[3]),
                            consistency_coefficient=float(coefficient),train_accuracy=correct/total,
                            validation_loss=val_loss,validation_accuracy=float(np.mean(np.argmax(vcls.numpy(),axis=1)==y_val_encoded)),
                            learning_rate=current_lr))
        if val_loss < best_loss-1e-6:
            best_loss=val_loss;best_epoch=epoch+1
            best_student=model.get_weights();best_teacher=teacher.get_weights()
            early_wait=lr_wait=0
        else:
            early_wait+=1;lr_wait+=1
        if epoch_callback is not None:
            epoch_callback(history[-1])
        if lr_wait >= settings['lr_patience']:
            optimizer.learning_rate.assign(max(current_lr*0.5,1e-6));lr_wait=0
        if early_wait >= settings['early_stopping_patience']:
            break
    if best_student is None:
        raise RuntimeError('No valid training checkpoint')
    model.set_weights(best_student);teacher.set_weights(best_teacher)
    import hashlib
    digest=hashlib.sha256(b''.join(a.tobytes() for a in initial)).hexdigest()
    return model,teacher,pd.DataFrame(history),dict(
        variant=variant,arm=arm,initial_student_sha256=digest,best_epoch=best_epoch,
        best_seen_validation_loss=best_loss,epochs_completed=len(history),seconds=time.perf_counter()-start,
        seen_training_rows=len(y_train),fitting_rows=len(y_fit),seen_validation_rows=len(y_val),
        smote=smote_audit,density={} if augmenter is None else augmenter.audit,
        selection='student_seen_validation_CE_plus_0.5_semantic_cosine_plus_L2',
        teacher_checkpoint='same_epoch_as_selected_student',teacher_BN='copy_student_running_statistics',
        teacher_dropout=False,student_dropout=True,unseen_data_used=False,
        status='exploratory_with_historical_unvalidated_prototypes')
