    if stiffness <= 0.0:
        return float(0.0), float(0.0)
    penetration = wp.max(radius - distance, 0.0)
    load = stiffness * (penetration / radius) * penetration
    value = load * penetration / 3.0
    # Interior barrier begins halfway through the compliant layer.
    h = 0.5 * radius
    if distance <= 0.0:
        return wp.inf, wp.inf
    if distance < h:
        t = h - distance
        log_ratio = wp.log(distance / h)
        value -= stiffness * t * t * log_ratio
        load += stiffness * t * (t / distance - 2.0 * log_ratio)
    return value, load
