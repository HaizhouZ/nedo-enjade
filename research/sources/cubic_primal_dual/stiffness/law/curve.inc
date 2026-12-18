        normal_stiffness = 2.0 * a * y / (1.0 + 2.0 * rho * a * y)
        # ref is the unweighted baseline normal load at the common initial state.
        # u = y + rho*F(y). F/ref = z + beta*(1-cos(freq*(z-1)))/freq, z=a*y*y/ref.
        if ref > 0.0 and beta != 0.0 and u > 0.0:
            z0 = normal_force / ref
            if z0 < 2.0:
                lo = cutlass.Float32(0.0)
                hi = cute.math.sqrt(2.0 * ref / a)
                for iteration in cutlass.range(26):
                    mid = 0.5 * (lo + hi)
                    z = a * mid * mid / ref
                    theta = freq * (z - 1.0)
                    load = a * mid * mid + ref * (beta / freq) * (1.0 - cute.math.cos(theta))
                    if mid + rho * load < u:
                        lo = mid
                    else:
                        hi = mid
                r = 0.5 * (lo + hi)
                z = a * r * r / ref
                theta = freq * (z - 1.0)
                normal_force = a * r * r + ref * (beta / freq) * (1.0 - cute.math.cos(theta))
                k = 2.0 * a * r * (1.0 + beta * cute.math.sin(theta))
                normal_stiffness = k / (1.0 + rho*k)
                if z0 == 1.0:
                    normal_force = a * y * y
                    normal_stiffness = 2.0 * a * y / (1.0 + 2.0 * rho * a * y)
