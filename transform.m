function transformed = meshTransform(meshTable, startRange, endRange)
    x = meshTable(:,1);
    y = meshTable(:,2);
    transformed = double([x,y]);
    scaling_factor = startRange + ((endRange - startRange) / 7) * (x - 1);

    y_transformed = y .* scaling_factor;

    transformed(:,1) = x;
    transformed(:,2) = y_transformed;
end

function transformed = taperMeshBezier(meshTable, startRange, endRange)
    P0 = startRange;
    P1 = startRange * 1.2; 
    P2 = endRange * 0.8;   
    P3 = endRange;
    
    x = meshTable(:,1);
    y = meshTable(:,2);

    t = (x - 1) / 7;
    scaling_factor = (1 - t).^3 * P0 + 3 * (1 - t).^2 .* t * P1 + 3 * (1 - t) .* t.^2 * P2 + t.^3 * P3;

    y_transformed = (y ./ y_max) .* scaling_factor;
    transformed = double([x, y_transformed]);
end

X_star_2_taper = meshTransform(X_star, 2, 0.5)
save()
