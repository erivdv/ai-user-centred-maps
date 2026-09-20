FROM wiktorn/overpass-api:0.7.57.2

COPY supervisord.conf /etc/supervisor/conf.d/supervisord.conf
COPY docker-entrypoint.sh /app/docker-entrypoint.sh
RUN sed -i "s/\r$//" /app/docker-entrypoint.sh /etc/supervisor/conf.d/supervisord.conf \
    && chmod +x /app/docker-entrypoint.sh

HEALTHCHECK --interval=259200s CMD echo "paper dump ready"

CMD ["/app/docker-entrypoint.sh"]